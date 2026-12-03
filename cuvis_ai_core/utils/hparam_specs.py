"""Derive ``HparamSpec`` objects from a node class's constructor.

One implementation serves both the gRPC catalog answer (core's own classes,
inline next to the manifest route) and ``scripts/emit_metadata.py`` (plugin
classes, written into a manifest). Neither caller gets an exception for one
bad parameter: a parameter whose type or default this module cannot turn
into a valid :class:`~cuvis_ai_schemas.plugin.HparamSpec`, even as ``json``,
is reported by name instead.

This module must stay free of ``torch`` and of
``cuvis_ai_core.node.node.Node`` at import time, so that importing it on its
own never pulls torch into a process that only answers a catalog RPC.
``derive_hparam_specs`` imports ``Node`` lazily, the same way
``cuvis_ai_core.utils.node_registry`` does. ``cuvis_ai_core.grpc.plugin_service``
pulls in torch through its other, pre-existing imports regardless, so this
guarantee covers only this module in isolation.
"""

from __future__ import annotations

import ast
import inspect
import math
import re
import textwrap
import types
from collections.abc import Iterable as ABCIterable
from collections.abc import Iterator
from collections.abc import Mapping as ABCMapping
from collections.abc import Sequence as ABCSequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

from cuvis_ai_schemas.plugin import HparamSpec

_UNION_ORIGINS: tuple[Any, ...] = (Union, types.UnionType)


@dataclass(frozen=True)
class DerivedHparams:
    """The result of deriving a node class's hyper-parameter specs.

    ``specs`` keeps signature order: the leaf class's own ``__init__``
    parameters first, then each base class walked, in the order the walk
    visits them. ``not_described`` lists the parameter names no
    :class:`HparamSpec` could be built for, not even as ``json``.
    """

    specs: dict[str, HparamSpec] = field(default_factory=dict)
    not_described: tuple[str, ...] = ()


def doc_summary_for(cls: type) -> str:
    """First paragraph of ``cls``'s docstring, collapsed to one line.

    Empty string when the class has no docstring. Shared by the gRPC catalog
    answer and ``emit_metadata`` so both report the same summary for a class.
    """
    doc = inspect.getdoc(cls)
    if not doc:
        return ""
    return _collapse(doc)


# ---------------------------------------------------------------------------
# Docstring parameter-description parsing: numpy "Parameters"/"Attributes"
# sections and Google "Args:" sections, a small parser over inspect.getdoc.
# ---------------------------------------------------------------------------
_NUMPY_SECTION_RE = re.compile(r"^(Parameters|Attributes)\s*\n-{3,}\s*$", re.MULTILINE)
_GOOGLE_ARGS_RE = re.compile(r"^Args:\s*$", re.MULTILINE)
_GOOGLE_ENTRY_RE = re.compile(
    r"^(?P<names>[^\s:][^:(\n]*?)\s*(?:\([^)]*\))?\s*:\s*(?P<rest>.*)$"
)
_NAME_LIST_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\s*,\s*[A-Za-z_][A-Za-z0-9_]*)*$")


def _collapse(text: str) -> str:
    """First paragraph of a block of text, whitespace collapsed."""
    first_para = text.strip().split("\n\n", 1)[0]
    return " ".join(first_para.split())


def _reads_as_prose(text: str) -> bool:
    """Whether the text after ``name :`` is a description, not a numpy type.

    A type is short and has no sentence in it (``int``, ``float, optional``,
    ``array-like of shape (n, c)``); a description runs longer or ends one.
    """
    return len(text.split()) > 6 or text.endswith(".") or ". " in text


def _parse_numpy_section(doc: str) -> dict[str, str]:
    """Parse a numpy-style ``Parameters``/``Attributes`` section.

    Each entry is an unindented ``name : type`` (or ``a, b : type`` line,
    shared description) followed by an indented body; the body's first
    paragraph is the description.
    """
    descriptions: dict[str, str] = {}
    match = _NUMPY_SECTION_RE.search(doc)
    if not match:
        return descriptions
    lines = doc[match.end() :].splitlines()

    current_names: list[str] | None = None
    body_lines: list[str] = []

    def flush() -> None:
        """Commit the entry gathered so far to ``descriptions``, first one wins."""
        if current_names and body_lines:
            text = _collapse("\n".join(body_lines))
            for name in current_names:
                descriptions.setdefault(name, text)

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue
        is_indented = line[:1].isspace()
        is_header = (not is_indented) and ":" in stripped
        if is_header:
            names_part, _, after_colon = stripped.partition(":")
            names_part = names_part.strip()
            if not _NAME_LIST_RE.match(names_part):
                # Not actually a "name : type" header; treat defensively as
                # the start of the next top-level section and stop.
                break
            flush()
            current_names = [n.strip() for n in names_part.split(",")]
            # numpy puts the type after the colon; some docstrings start the
            # description there, and it would be lost with the type.
            after_colon = after_colon.strip()
            body_lines = [after_colon] if _reads_as_prose(after_colon) else []
            i += 1
            continue
        if not is_indented:
            # An unindented, non-header line: the next top-level section.
            break
        body_lines.append(stripped)
        i += 1
    flush()
    return descriptions


def _parse_google_args(doc: str) -> dict[str, str]:
    """Parse a Google-style ``Args:`` section.

    Entries look like ``name (type): text`` or ``name: text``, possibly
    naming several comma-separated parameters that share one description,
    with continuation lines indented further than the entry itself.
    """
    descriptions: dict[str, str] = {}
    match = _GOOGLE_ARGS_RE.search(doc)
    if not match:
        return descriptions
    lines = doc[match.end() :].splitlines()

    current_names: list[str] | None = None
    body_lines: list[str] = []
    entry_indent: int | None = None

    def flush() -> None:
        """Commit the entry gathered so far to ``descriptions``, first one wins."""
        if current_names and body_lines:
            text = _collapse("\n".join(body_lines))
            for name in current_names:
                descriptions.setdefault(name, text)

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue
        indent = len(line) - len(line.lstrip(" "))
        if entry_indent is None:
            entry_indent = indent
        if indent > entry_indent and current_names is not None:
            body_lines.append(stripped)
            i += 1
            continue
        if indent < entry_indent:
            break  # dedented past the Args: block
        entry_match = _GOOGLE_ENTRY_RE.match(stripped)
        if not entry_match or not _NAME_LIST_RE.match(
            entry_match.group("names").strip()
        ):
            break
        flush()
        current_names = [n.strip() for n in entry_match.group("names").split(",")]
        body_lines = [entry_match.group("rest")]
        i += 1
    flush()
    return descriptions


def _section_descriptions(doc: str | None) -> dict[str, str]:
    """Numpy and Google section descriptions from one docstring, numpy winning on overlap."""
    if not doc:
        return {}
    merged = _parse_google_args(doc)
    merged.update(_parse_numpy_section(doc))
    return merged


def _docstring_descriptions(cls: type) -> dict[str, str]:
    """Parameter descriptions from ``cls``'s own docstring (not its ``__init__``)."""
    return _section_descriptions(inspect.getdoc(cls))


def _init_docstring_descriptions(init: Any) -> dict[str, str]:
    """Parameter descriptions from the ``__init__`` method's own docstring."""
    return _section_descriptions(inspect.getdoc(init))


# ---------------------------------------------------------------------------
# Base-class walk
# ---------------------------------------------------------------------------
def _own_init(klass: type) -> Any | None:
    """``klass.__init__`` when ``klass`` itself defines it, else ``None``."""
    return vars(klass).get("__init__")


def _accepts_var_keyword(func: Any) -> bool:
    """Whether ``func``'s signature has a ``**kwargs``-style parameter."""
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):
        return False
    return any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values()
    )


def _declared_parameters(init: Any) -> list[inspect.Parameter]:
    """``init``'s own declared parameters (never the receiver, ``*args``, ``**kwargs``)."""
    try:
        signature = inspect.signature(init)
    except (TypeError, ValueError):
        return []
    # The receiver is the first parameter, whatever it is called.
    return [
        p
        for p in list(signature.parameters.values())[1:]
        if p.kind
        not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]


def _walk_classes(node_class: type, stop_at: type) -> list[tuple[type, Any]]:
    """``(class, its own __init__ or None)`` pairs the hparam walk visits, leaf first.

    ``node_class`` always takes part. Each following class of the MRO takes
    part too, with ``None`` when it defines no ``__init__`` of its own (it can
    still carry ``HPARAM_EXCLUDE`` and ``HPARAM_SPECS``), until the walk ends:
    before ``stop_at``, before a class owned by ``torch`` or ``builtins``, and
    after the first class whose own ``__init__`` accepts no ``**kwargs``, since
    nothing a caller passes can travel past it.
    """
    walked: list[tuple[type, Any]] = []
    for klass in node_class.mro():
        if walked:
            module = klass.__module__ or ""
            if (
                klass is stop_at
                or module == "builtins"
                or module.split(".")[0] == "torch"
            ):
                break
        own = _own_init(klass)
        walked.append((klass, own))
        if own is not None and not _accepts_var_keyword(own):
            break
    return walked


# ---------------------------------------------------------------------------
# Calls to a constructor further down: which names a class binds itself
# ---------------------------------------------------------------------------
_POSITIONAL_KINDS = (
    inspect.Parameter.POSITIONAL_ONLY,
    inspect.Parameter.POSITIONAL_OR_KEYWORD,
)


@dataclass(frozen=True)
class _Call:
    """One call from a constructor to a constructor behind its class."""

    target: int  # the place behind the calling class it reaches; past the end for none
    bound: frozenset[str]  # names it binds by keyword or position
    open: frozenset[str]  # names it may bind by position: the source does not show
    forwards: bool  # passes the caller's ``**kwargs`` on
    opaque: bool  # unpacks a mapping that is not written out in the call


_Verdict = Literal["free", "fixed", "open"]


@dataclass
class _BaseCalls:
    """The calls a constructor makes to the constructors behind its class.

    ``calls`` is ``None`` when the constructor's source cannot be read, and
    ``anchor_unknown`` is set when a call names a class this module cannot
    place. In both cases, and when there is no call at all, nothing a caller
    passes is known to arrive behind the class.
    """

    calls: list[_Call] | None = None
    anchor_unknown: bool = False
    passes_positional: bool = False

    def reaches(self, place: int) -> bool:
        """Whether a call reaches the constructor at ``place`` or one before it."""
        if self.calls is None or self.anchor_unknown:
            return False
        return any(place >= call.target for call in self.calls)

    def verdict(self, place: int, name: str) -> _Verdict:
        """What the calls settle for the parameter ``name`` of the class at ``place``.

        ``"free"``: every call that reaches its constructor passes the caller's
        keywords on and leaves the name unbound, so a caller can set it.
        ``"fixed"``: the source decides that a caller cannot, because every
        such call binds the name or keeps the keywords to itself.
        ``"open"``: anything else, which is reported instead of guessed: no
        call reaches the constructor, the calls disagree, or one of them may
        bind the name in a way the source does not show.
        """
        if self.calls is None or self.anchor_unknown:
            return "open"
        verdicts: set[_Verdict] = set()
        for call in self.calls:
            if place >= call.target:
                if name in call.bound:
                    verdicts.add("fixed")
                elif name in call.open or call.opaque:
                    verdicts.add("open")
                else:
                    verdicts.add("free" if call.forwards else "fixed")
            elif call.forwards and name in call.bound:
                # A second value would arrive at this same call through **kwargs.
                verdicts.add("fixed")
            elif call.forwards and call.opaque:
                verdicts.add("open")
        return verdicts.pop() if len(verdicts) == 1 else "open"


_NESTED_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
_AMBIGUOUS = -2  # a written class name that two classes of the chain answer to


def _own_scope_nodes(node: ast.AST) -> Iterator[ast.AST]:
    """The nodes below ``node`` in source order, without the bodies of scopes nested in it."""
    for child in ast.iter_child_nodes(node):
        yield child
        if not isinstance(child, _NESTED_SCOPES):
            yield from _own_scope_nodes(child)


def _base_calls(
    init: Any,
    klass: type,
    behind: list[tuple[type, list[str]]],
    star_may_hold_values: bool,
) -> _BaseCalls:
    """The calls ``init``, the constructor of ``klass``, makes to constructors behind it.

    ``behind`` holds the classes behind ``klass``, nearest first, each with the
    names the constructor a call on it reaches takes by position (its own, or
    the next one's when it defines none). ``star_may_hold_values`` says that a
    class above passes positional arguments on, so this constructor's own
    ``*args`` is not known to be empty.

    Three forms of call are read. ``super().__init__(...)`` and
    ``super(klass, self).__init__(...)`` reach the nearest constructor,
    ``super(Other, self).__init__(...)`` the one behind ``Other``, and
    ``Base.__init__(self, ...)`` the one of the class it names. An
    ``__init__`` call on anything else is no constructor call of the chain,
    and neither is one inside a function or class defined in the constructor.
    """
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(init)))
    except (OSError, TypeError, SyntaxError):
        return _BaseCalls()
    if not tree.body or not isinstance(
        tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)
    ):
        return _BaseCalls()

    function = inspect.unwrap(init)
    namespace = getattr(function, "__globals__", {})
    parameters = inspect.signature(function).parameters
    own_star = next(
        (
            n
            for n, p in parameters.items()
            if p.kind is inspect.Parameter.VAR_POSITIONAL
        ),
        None,
    )
    own_kwargs = next(
        (n for n, p in parameters.items() if p.kind is inspect.Parameter.VAR_KEYWORD),
        None,
    )
    chain = [klass] + [later for later, _ in behind]
    end = len(behind)

    def place_of(node: ast.AST) -> int | None:
        """Where the class ``node`` names sits behind ``klass``; -1 for ``klass`` itself.

        ``None`` for no class of the chain, and ``_AMBIGUOUS`` for a name this
        module cannot look up that two classes of the chain answer to.
        """
        resolved = _resolve_dotted(node, namespace)
        if resolved is not None:
            for index, candidate in enumerate(chain):
                if candidate is resolved:
                    return index - 1
            return None
        written = getattr(node, "attr", getattr(node, "id", None))
        named = [
            i for i, candidate in enumerate(chain) if candidate.__name__ == written
        ]
        if len(named) > 1:
            return _AMBIGUOUS
        return named[0] - 1 if named else None

    def reached_by(receiver: ast.AST) -> tuple[int, int] | None:
        """The place a call on ``receiver`` reaches and the arguments to skip.

        ``None`` for a receiver that is no class of the chain, and place -1
        for a class the source does not let this function place.
        """
        if (
            isinstance(receiver, ast.Call)
            and isinstance(receiver.func, ast.Name)
            and receiver.func.id == "super"
        ):
            if not receiver.args:
                return 0, 0
            anchor = place_of(receiver.args[0])
            if anchor is None or anchor == _AMBIGUOUS:
                return -1, 0
            return anchor + 1, 0
        named = place_of(receiver)
        if named == _AMBIGUOUS:
            return -1, 1
        if named is None or named < 0:
            return None
        return named, 1  # Base.__init__(self, ...) passes self first

    found: list[_Call] = []
    result = _BaseCalls(calls=found)
    for node in _own_scope_nodes(tree.body[0]):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "__init__"
        ):
            continue
        reached = reached_by(node.func.value)
        if reached is None:
            continue
        target, skip = reached
        if target < 0:
            result.anchor_unknown = True
            continue
        names = behind[target][1] if target < end else []
        bound, unknown, positional = _bound_by_position(
            node.args[skip:], names, own_star, star_may_hold_values
        )
        result.passes_positional = result.passes_positional or positional
        forwards = opaque = False
        for keyword in node.keywords:
            if keyword.arg is not None:
                bound.add(keyword.arg)
                continue
            keys, passes_own, hidden = _unpacked_keywords(keyword.value, own_kwargs)
            bound |= keys
            forwards = forwards or passes_own
            opaque = opaque or hidden
        found.append(
            _Call(
                target=min(target, end),
                bound=frozenset(bound),
                open=frozenset(unknown),
                forwards=forwards,
                opaque=opaque,
            )
        )
    return result


def _resolve_dotted(node: ast.AST, namespace: dict[str, Any]) -> Any:
    """The object a plain or dotted name stands for in ``namespace``, or ``None``."""
    if isinstance(node, ast.Name):
        return namespace.get(node.id)
    if isinstance(node, ast.Attribute):
        owner = _resolve_dotted(node.value, namespace)
        return None if owner is None else getattr(owner, node.attr, None)
    return None


def _bound_by_position(
    args: list[ast.expr],
    names: list[str],
    own_star: str | None,
    star_may_hold_values: bool,
) -> tuple[set[str], list[str], bool]:
    """The names positional call arguments land on, those left open, and whether any is passed.

    A starred tuple or list written out in the call counts its items. The
    calling constructor's own ``*args`` is empty when it is the entry point,
    since a node is built from keywords. Where the number of values is not
    known (any other starred value, or the constructor's own ``*args`` below
    a class that passes positions on), which of the remaining names are bound
    is open: they come back as the second value.
    """
    bound: set[str] = set()
    position = 0
    for arg in args:
        count: int | None = 1
        if isinstance(arg, ast.Starred):
            value = arg.value
            if isinstance(value, (ast.Tuple, ast.List)):
                starred_inside = any(isinstance(e, ast.Starred) for e in value.elts)
                count = None if starred_inside else len(value.elts)
            elif isinstance(value, ast.Name) and value.id == own_star:
                count = None if star_may_hold_values else 0
            else:
                count = None
        if count is None:
            return bound, names[position:], True
        bound.update(names[position : position + count])
        position += count
    return bound, [], position > 0


def _unpacked_keywords(
    node: ast.AST, own_kwargs: str | None
) -> tuple[set[str], bool, bool]:
    """What a ``**value`` in a call passes: its written-out keys, and two flags.

    The first flag says that the constructor's own ``**kwargs`` are in it, the
    second that it holds something the source does not show. ``{"a": 1}``,
    ``dict(a=1)`` and mappings nested in them are read; any other value, a
    name or a call, is not.
    """
    if isinstance(node, ast.Name) and node.id == own_kwargs:
        return set(), True, False
    keys: set[str] = set()
    forwards = opaque = False
    parts: list[ast.AST] = []
    if isinstance(node, ast.Dict):
        for key, value in zip(node.keys, node.values, strict=True):
            if key is None:  # a mapping unpacked inside the literal
                parts.append(value)
            elif isinstance(key, ast.Constant) and isinstance(key.value, str):
                keys.add(key.value)
            else:
                opaque = True  # a key that is computed
    elif (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "dict"
    ):
        parts.extend(node.args)
        for keyword in node.keywords:
            if keyword.arg is not None:
                keys.add(keyword.arg)
            else:
                parts.append(keyword.value)
    else:
        return set(), False, True
    for part in parts:
        part_keys, part_forwards, part_opaque = _unpacked_keywords(part, own_kwargs)
        keys |= part_keys
        forwards = forwards or part_forwards
        opaque = opaque or part_opaque
    return keys, forwards, opaque


# ---------------------------------------------------------------------------
# HPARAM_EXCLUDE / HPARAM_SPECS
# ---------------------------------------------------------------------------
_ALLOWED_SPEC_KEYS = {"min", "max", "choices", "description"}


def _united_exclude(classes: list[type]) -> set[str]:
    """``HPARAM_EXCLUDE`` united along ``classes`` (subclass and bases alike)."""
    names: set[str] = set()
    for klass in classes:
        raw = klass.__dict__.get("HPARAM_EXCLUDE")
        if raw:
            names.update(raw)
    return names


def _merged_hparam_specs(classes: list[type]) -> dict[str, dict[str, Any]]:
    """Merge ``HPARAM_SPECS`` along ``classes`` (leaf first), subclass wins field by field.

    A field set to ``None`` on a more-derived class clears that field rather
    than overwriting it with ``None``.
    """
    merged: dict[str, dict[str, Any]] = {}
    for klass in reversed(classes):  # most-base first, so the leaf applies last
        own_specs = klass.__dict__.get("HPARAM_SPECS")
        if not own_specs:
            continue
        for name, fields in own_specs.items():
            for key in fields:
                if key not in _ALLOWED_SPEC_KEYS:
                    raise ValueError(
                        f"{klass.__name__}.HPARAM_SPECS[{name!r}] has unknown key "
                        f"{key!r}; allowed keys are {sorted(_ALLOWED_SPEC_KEYS)}."
                    )
            current = merged.setdefault(name, {})
            for key, value in fields.items():
                if value is None:
                    current.pop(key, None)
                else:
                    current[key] = value
    return merged


def _validate_hparam_specs_ownership(
    classes: list[type], offered_names: set[str]
) -> None:
    """A name in a class's own ``HPARAM_SPECS`` must be offered by some class of its chain."""
    for klass in classes:
        own_specs = klass.__dict__.get("HPARAM_SPECS")
        if not own_specs:
            continue
        for name in own_specs:
            if name not in offered_names:
                raise ValueError(
                    f"{klass.__name__}.HPARAM_SPECS names {name!r}, which no class "
                    f"in its chain takes as a constructor parameter."
                )


# ---------------------------------------------------------------------------
# Type resolution
# ---------------------------------------------------------------------------
@dataclass
class _TypeResolution:
    """What a (possibly list-wrapped) annotation resolves to."""

    kind: str  # "int" | "float" | "bool" | "str" | "enum" | "json" | "unsupported"
    choices: list[Any] | None = None
    is_list: bool = False
    list_note: str = ""


def _unwrap_annotated(annotation: Any) -> Any:
    if hasattr(annotation, "__metadata__"):
        return get_args(annotation)[0]
    return annotation


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, float) and math.isfinite(value)


def _scalar_type_name(value: Any) -> str | None:
    """The hparam ``type`` name of a bare Python scalar, or ``None``."""
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    return None


def _enum_choices(enum_cls: type[Enum]) -> list[Any] | None:
    """The enum's member values as hparam choices, or ``None`` when they do not qualify."""
    values = [member.value for member in enum_cls]
    if any(isinstance(v, bool) for v in values):
        return None
    if not all(isinstance(v, str) or _is_finite_number(v) for v in values):
        return None
    if len({v for v in values}) != len(values):
        return None
    return values


def _literal_kind(args: tuple[Any, ...]) -> tuple[str, list[Any]] | None:
    """Classify non-``None`` ``Literal[...]`` members: ``("bool", [])`` or ``("enum", choices)``."""
    if not args:
        return None
    if all(isinstance(a, bool) for a in args):
        return ("bool", [])
    if all((isinstance(a, str) or _is_finite_number(a)) for a in args) and not any(
        isinstance(a, bool) for a in args
    ):
        if len({a for a in args}) != len(args):
            return None
        return ("enum", list(args))
    return None


def _is_union(annotation: Any) -> list[Any] | None:
    """The members of a ``Union``/``X | Y`` annotation, or ``None`` if it is not one."""
    if get_origin(annotation) in _UNION_ORIGINS:
        return list(get_args(annotation))
    return None


def _resolve_list_item(item_annotation: Any) -> _TypeResolution | None:
    """Resolve a list/sequence's item type; ``None`` means the outer list is not describable
    as "a list of ``type``" (nested list, unsupported item, or an item that is itself json)."""
    inner = _resolve_type(item_annotation)
    if inner.kind in ("unsupported", "json") or inner.is_list:
        return None
    if _allows_none(item_annotation):
        return None  # the nullable flag is the whole parameter's, not an item's
    return inner


def _resolve_list_shaped(
    item_annotation: Any, *, list_note: str = ""
) -> _TypeResolution:
    """Resolve one list-shaped annotation's item type to its list-wrapped ``_TypeResolution``.

    Shared by the plain-list, variadic-tuple and fixed-arity-tuple branches of
    ``_resolve_type``: each reduces to "resolve the item, and on ``None``
    resolve it again to tell an unsupported item from one json already
    carries."
    """
    inner = _resolve_list_item(item_annotation)
    if inner is None:
        return _TypeResolution(
            kind="unsupported"
            if _resolve_type(item_annotation).kind == "unsupported"
            else "json"
        )
    return _TypeResolution(
        kind=inner.kind, choices=inner.choices, is_list=True, list_note=list_note
    )


def _allows_none(annotation: Any) -> bool:
    """Whether ``annotation`` is a union with ``None`` or a ``Literal`` that holds it."""
    unwrapped = _unwrap_annotated(annotation)
    members = _is_union(unwrapped)
    if members is not None:
        return type(None) in members
    return get_origin(unwrapped) is Literal and None in get_args(unwrapped)


def _resolve_type(annotation: Any) -> _TypeResolution:
    """Resolve an annotation (already unwrapped of ``Annotated``) to a ``_TypeResolution``."""
    annotation = _unwrap_annotated(annotation)

    if annotation is Any or annotation is inspect.Parameter.empty:
        return _TypeResolution(kind="json")
    if annotation is type(None):
        return _TypeResolution(kind="json")

    origin = get_origin(annotation)

    if origin is Literal:
        # None is the nullable flag's business; an enum member stands for its value.
        members = tuple(
            a.value if isinstance(a, Enum) else a
            for a in get_args(annotation)
            if a is not None
        )
        classified = _literal_kind(members)
        if classified is None:
            json_able = all(isinstance(m, (str, int, float)) for m in members)
            return _TypeResolution(kind="json" if json_able else "unsupported")
        literal_kind, literal_choices = classified
        return _TypeResolution(kind=literal_kind, choices=literal_choices or None)

    union_members = _is_union(annotation)
    if union_members is not None:
        return _resolve_union(union_members)

    if annotation is bool:
        return _TypeResolution(kind="bool")
    if annotation is int:
        return _TypeResolution(kind="int")
    if annotation is float:
        return _TypeResolution(kind="float")
    if annotation is str:
        return _TypeResolution(kind="str")
    if annotation is Path:
        return _TypeResolution(kind="str")
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        enum_choices = _enum_choices(annotation)
        return (
            _TypeResolution(kind="enum", choices=enum_choices)
            if enum_choices is not None
            # No scalar choices to offer: json carries the value where it can.
            else _TypeResolution(kind="json")
        )

    if origin in (list, ABCSequence, ABCIterable) or annotation in (
        list,
        ABCSequence,
        ABCIterable,
    ):
        args = get_args(annotation)
        item_annotation = args[0] if args else Any
        return _resolve_list_shaped(item_annotation)

    if annotation is tuple or origin is tuple:
        args = get_args(annotation)
        if len(args) == 2 and args[1] is Ellipsis:
            return _resolve_list_shaped(args[0])
        if args and all(a == args[0] for a in args):
            return _resolve_list_shaped(
                args[0], list_note=f"Exactly {len(args)} values."
            )
        return _TypeResolution(kind="json")  # a bare or heterogeneous tuple

    mapping_like = annotation if origin is None else origin
    if isinstance(mapping_like, type) and issubclass(mapping_like, ABCMapping):
        return _TypeResolution(kind="json")  # dict, Mapping, a TypedDict

    return _TypeResolution(kind="unsupported")


def _resolve_union(members: list[Any]) -> _TypeResolution:
    """Resolve the non-``None`` members of a union; ``None`` among them means nullable.

    The nullable flag itself is applied by the caller (it lives on the spec,
    not the type resolution); this only classifies the union's shape.
    """
    real = [m for m in members if m is not type(None)]
    if len(real) == 1:
        return _resolve_type(real[0])
    if set(real) == {int, float}:
        return _TypeResolution(kind="float")
    if set(real) == {str, Path}:
        return _TypeResolution(kind="str")
    enum_members = [m for m in real if isinstance(m, type) and issubclass(m, Enum)]
    if len(enum_members) == 1 and any(m is str for m in real):
        return _resolve_type(enum_members[0])
    resolved = [_resolve_type(m) for m in real]
    if all(r.kind == "unsupported" for r in resolved):
        return _TypeResolution(kind="unsupported")
    return _TypeResolution(kind="json")


# ---------------------------------------------------------------------------
# Default conversion
# ---------------------------------------------------------------------------
def _convert_default(value: Any) -> Any:
    """Convert a Python default to JSON, recursively: tuple to list, enum to value, Path to text."""
    if isinstance(value, Enum):
        return _convert_default(value.value)
    if isinstance(value, Path):
        # The same text on every platform, so a manifest written on Windows
        # passes the drift check on Linux.
        return value.as_posix()
    if isinstance(value, (tuple, list)):
        return [_convert_default(v) for v in value]
    if isinstance(value, dict):
        # Keys stay as they are. JSON has string keys only and the schema
        # refuses any other, so such a default ends up not described instead
        # of being published under keys the constructor never saw.
        return {key: _convert_default(v) for key, v in value.items()}
    return value


# ---------------------------------------------------------------------------
# Per-parameter spec building, with the fallback chain
# ---------------------------------------------------------------------------
def _try_build_spec(
    *,
    kind: str,
    choices: list[Any] | None,
    is_list: bool,
    required: bool,
    default: Any,
    nullable: bool,
    description: str,
) -> HparamSpec | None:
    kwargs: dict[str, Any] = {
        "type": kind,
        "is_list": is_list,
        "required": required,
        "nullable": nullable,
        "description": description,
    }
    if choices:
        kwargs["choices"] = choices
    if not required:
        kwargs["default"] = default
    try:
        return HparamSpec(**kwargs)
    except Exception:
        return None


def _json_fallback(
    *, required: bool, default: Any, nullable: bool, description: str
) -> HparamSpec | None:
    if required:
        return _try_build_spec(
            kind="json",
            choices=None,
            is_list=False,
            required=True,
            default=None,
            nullable=nullable,
            description=description,
        )
    converted = _convert_default(default)
    return _try_build_spec(
        kind="json",
        choices=None,
        is_list=False,
        required=False,
        default=converted,
        nullable=nullable or converted is None,
        description=description,
    )


def _build_spec(
    resolution: _TypeResolution,
    *,
    required: bool,
    default: Any,
    nullable: bool,
    description: str,
) -> HparamSpec | None:
    """Fallback chain: the derived type, then ``json``, then give up (``None``)."""
    if resolution.kind not in ("unsupported", "json"):
        converted_default = None if required else _convert_default(default)
        spec = _try_build_spec(
            kind=resolution.kind,
            choices=resolution.choices,
            is_list=resolution.is_list,
            required=required,
            default=converted_default,
            nullable=nullable,
            description=description,
        )
        if spec is not None:
            return spec
    if resolution.kind == "json":
        return _json_fallback(
            required=required,
            default=default,
            nullable=nullable,
            description=description,
        )
    if resolution.kind == "unsupported":
        return None
    return _json_fallback(
        required=required, default=default, nullable=nullable, description=description
    )


def _describe_parameter(
    param: inspect.Parameter, annotation: Any, *, description: str
) -> HparamSpec | None:
    """Build the spec for one parameter, or ``None`` when nothing can describe it."""
    if param.kind is inspect.Parameter.POSITIONAL_ONLY:
        return None  # a node is built from keywords: it cannot be set by name
    required = param.default is inspect.Parameter.empty
    default = None if required else param.default
    nullable = (not required) and default is None

    annotation_known = annotation is not inspect.Parameter.empty and not isinstance(
        annotation, str
    )

    if annotation_known:
        resolution = _resolve_type(annotation)
        if _allows_none(annotation):
            nullable = True
    else:
        resolution = _TypeResolution(kind="unsupported")

    if resolution.kind == "unsupported" and not annotation_known and not required:
        # Fully unannotated (no annotation at all, or an unresolved forward
        # reference): a scalar default picks that scalar type; any other
        # default (including None) falls through to the json fallback below.
        scalar_kind = _scalar_type_name(default) if default is not None else None
        resolution = (
            _TypeResolution(kind=scalar_kind)
            if scalar_kind is not None
            else _TypeResolution(kind="json")
        )

    if resolution.kind == "unsupported" and annotation_known:
        return None  # the annotation is known and is not JSON-capable at all
    if resolution.kind == "unsupported" and required:
        return None  # unannotated and required: no default to fall back on

    full_description = (
        f"{description} {resolution.list_note}".strip()
        if resolution.list_note
        else description
    )

    try:
        return _build_spec(
            resolution,
            required=required,
            default=default,
            nullable=nullable,
            description=full_description,
        )
    except RecursionError:
        return None  # a default that contains itself


def _resolved_annotations(init: Any) -> dict[str, Any]:
    """The annotations of ``init`` by parameter name, each resolved where it can be.

    ``get_type_hints`` fails as a whole on one name it cannot resolve, such as
    one imported only under ``TYPE_CHECKING``. Each annotation is then
    resolved by itself, and one that still cannot be is recorded as missing
    (``inspect.Parameter.empty``), so it costs only its own parameter the type.
    """
    try:
        return get_type_hints(init)
    except Exception:
        pass
    function = inspect.unwrap(init)
    globalns = getattr(function, "__globals__", {})
    resolved: dict[str, Any] = {}
    for name, raw in getattr(function, "__annotations__", {}).items():
        holder = types.SimpleNamespace(__annotations__={name: raw})
        try:
            resolved.update(get_type_hints(holder, globalns=globalns))
        except Exception:
            resolved[name] = inspect.Parameter.empty
    return resolved


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def derive_hparam_specs(node_class: type) -> DerivedHparams:
    """Derive the hyper-parameter specs of ``node_class``'s constructor.

    Walks ``node_class``'s own ``__init__`` and each base class's
    ``__init__`` while the one before it accepts ``**kwargs``, stopping
    before ``cuvis_ai_core.node.node.Node`` and before a base owned by
    ``torch`` or ``builtins``. A name a class fixes explicitly in its own
    ``super().__init__(...)`` call is not inherited from any base behind
    that call; neither is a name listed, on any class of the chain, in
    ``HPARAM_EXCLUDE``. ``HPARAM_SPECS`` refines the derived spec of a name
    the chain already offers; ``choices`` there promotes a ``str``/``int``/
    ``float`` parameter to ``enum``. The subclass wins on a repeated name.
    A positional-only parameter is reported as not described: a node is
    built from keywords. So is a parameter of a base class that the calls
    reaching its constructor neither clearly pass on nor clearly bind (see
    ``_BaseCalls.verdict``): it is never offered on a guess.

    Returns the specs in signature order (the leaf class's own parameters
    first) and the names of parameters no :class:`HparamSpec` could be built
    for, even as ``json``.
    """
    from cuvis_ai_core.node.node import Node  # local: keep this module torch-free

    walked = _walk_classes(node_class, stop_at=Node)
    classes = [klass for klass, _ in walked]
    inits = [(klass, init) for klass, init in walked if init is not None]
    excluded = _united_exclude(classes)

    # Every parameter a constructor of the chain declares, before anything is
    # taken away: the positions a positional super().__init__ argument lands
    # on, and the names an HPARAM_SPECS entry may target (an entry for a name
    # that is excluded or fixed further up is dropped silently, not an error).
    declared = {klass: _declared_parameters(init) for klass, init in inits}
    declared_names = {p.name for params in declared.values() for p in params}

    # A name a class fixes in its super().__init__ call cannot be passed by a
    # caller any more: a second value for it would reach the same constructor.
    # That holds for every class behind the call, not only for the next one.
    # A call on a class reaches its own constructor, or the next one behind
    # it when it defines none.
    reached: dict[type, list[str]] = {}
    names: list[str] = []
    for klass, init in reversed(walked):
        if init is not None:
            names = [p.name for p in declared[klass] if p.kind in _POSITIONAL_KINDS]
        reached[klass] = names

    own_params = {klass: list(params) for klass, params in declared.items()}
    unsure_names: dict[str, None] = {}  # in the order met; reported below
    # The caller reaches the first constructor of the chain; every other one
    # runs only when a constructor that runs calls it.
    reached_classes = {klass for klass, _ in inits[:1]}
    positions_passed_on = False
    for index, (klass, init) in enumerate(walked):
        later = walked[index + 1 :]
        if init is None or not later or klass not in reached_classes:
            continue
        behind = [(later_klass, reached[later_klass]) for later_klass, _ in later]
        calls = _base_calls(init, klass, behind, positions_passed_on)
        positions_passed_on = positions_passed_on or calls.passes_positional
        for place, (later_klass, _) in enumerate(later):
            if calls.reaches(place):
                reached_classes.add(later_klass)
            if later_klass not in own_params:
                continue
            kept = []
            for param in own_params[later_klass]:
                verdict = calls.verdict(place, param.name)
                if verdict == "free":
                    kept.append(param)
                elif verdict == "open":
                    unsure_names[param.name] = None
            own_params[later_klass] = kept

    # Signature order, leaf first. On a repeated name the subclass's own
    # declaration is the one a caller reaches, so it is the one described.
    offered: dict[str, tuple[type, Any, inspect.Parameter]] = {}
    for klass, init in inits:
        for param in own_params[klass]:
            if param.name not in excluded:
                offered.setdefault(param.name, (klass, init, param))

    _validate_hparam_specs_ownership(classes, declared_names)
    merged_specs = _merged_hparam_specs(classes)

    class_docs: dict[type, dict[str, str]] = {}
    init_docs: dict[type, dict[str, str]] = {}
    hints: dict[type, dict[str, Any]] = {}

    specs: dict[str, HparamSpec] = {}
    not_described: list[str] = []

    for name, (klass, init, param) in offered.items():
        if klass not in hints:
            class_docs[klass] = _docstring_descriptions(klass)
            init_docs[klass] = _init_docstring_descriptions(init)
            hints[klass] = _resolved_annotations(init)
        description = class_docs[klass].get(name, "")
        description = init_docs[klass].get(name, description)

        annotation = hints[klass].get(name, param.annotation)
        spec = _describe_parameter(param, annotation, description=description)

        override = merged_specs.get(name)
        if spec is not None and override:
            spec = _apply_override(spec, override, name, klass)

        if spec is None:
            not_described.append(name)
        else:
            specs[name] = spec

    # A name the source of a base constructor call leaves open is reported like
    # one nothing can describe, unless a nearer class offers it or it is excluded.
    not_described.extend(
        name for name in unsure_names if name not in offered and name not in excluded
    )

    return DerivedHparams(specs=specs, not_described=tuple(not_described))


def _apply_override(
    spec: HparamSpec, override: dict[str, Any], name: str, klass: type
) -> HparamSpec | None:
    """Apply a merged ``HPARAM_SPECS`` entry on top of a derived spec.

    Returns ``None`` when the resulting combination of bounds, choices and
    default is one the schema itself refuses (an inverted range, a default
    outside the narrowed bounds, a default that no longer matches a
    promoted ``enum``'s choices, and so on): that is a per-parameter failure
    like any other in this module, reported through ``not_described`` rather
    than raised. A ``choices`` override on a type that can never take
    choices (``bool``, ``json``) is a different kind of mistake, an
    irreconcilable declaration rather than a value the schema refuses, and
    stays a hard :class:`ValueError`.
    """
    data = spec.model_dump(by_alias=True)
    if "description" in override:
        data["description"] = override["description"]
    if "min" in override:
        data["min"] = override["min"]
    if "max" in override:
        data["max"] = override["max"]
    if "choices" in override:
        choices = override["choices"]
        if spec.type == "enum":
            data["choices"] = choices
        elif spec.type in ("str", "int", "float"):
            data["type"] = "enum"
            data["choices"] = choices
        else:
            raise ValueError(
                f"{klass.__name__}.HPARAM_SPECS[{name!r}] sets 'choices' on a "
                f"{spec.type!r} parameter; only 'str', 'int', 'float' and 'enum' "
                "accept choices."
            )
    try:
        return HparamSpec(**data)
    except Exception:
        return None


__all__ = ["DerivedHparams", "derive_hparam_specs", "doc_summary_for"]
