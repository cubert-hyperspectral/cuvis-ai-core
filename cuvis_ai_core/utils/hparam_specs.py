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


class HparamDeclarationError(ValueError):
    """A class declares ``HPARAM_SPECS`` or ``HPARAM_EXCLUDE`` in a way that cannot hold.

    The mistake is in the class itself, not in the environment it is imported
    into, so ``emit_metadata`` fails on it with and without ``--strict``.
    """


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
_NUMPY_PARAMETERS_RE = re.compile(r"^Parameters\s*\n-{3,}\s*$", re.MULTILINE)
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
    """Parse a numpy-style ``Parameters`` section, or ``Attributes`` where there is none.

    ``Parameters`` is the section that describes what the constructor takes;
    ``Attributes`` describes the object's state and only stands in for a
    docstring without a ``Parameters`` section, wherever it sits.
    Each entry is an unindented ``name : type`` (or ``a, b : type`` line,
    shared description) followed by an indented body; the body's first
    paragraph is the description.
    """
    descriptions: dict[str, str] = {}
    match = _NUMPY_PARAMETERS_RE.search(doc) or _NUMPY_SECTION_RE.search(doc)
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
            if body_lines:
                body_lines.append("")  # the paragraph break _collapse cuts at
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
    with continuation lines indented further than the entry itself. The
    entry's first paragraph is the description.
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
            if body_lines:
                body_lines.append("")  # the paragraph break _collapse cuts at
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


def _keyword_receiver(init: Any) -> str | None:
    """The name of ``init``'s receiver when a keyword of that name would be taken for it.

    ``None`` for a receiver that is positional-only: its name is then free for
    a keyword that travels on in ``**kwargs``.
    """
    try:
        parameters = list(inspect.signature(init).parameters.values())
    except (TypeError, ValueError):
        return None
    if parameters and parameters[0].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD:
        return parameters[0].name
    return None


def _is_plain_method(init: Any) -> bool:
    """Whether ``init`` takes a receiver first and has a signature to read.

    Only a function defined with ``def`` (or a wrapper that keeps one) gets the
    instance as its first argument. A static or class method, a callable object
    or a ``functools.partial`` is called without it, so its first parameter
    would be dropped for a receiver it never gets. Something without a
    signature (a ``partialmethod``) would read as a constructor without
    parameters.
    """
    if not inspect.isfunction(init):
        return False
    try:
        inspect.signature(init)
    except (TypeError, ValueError):
        return False
    return True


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
        if own is not None and not _is_plain_method(own):
            raise TypeError(
                f"{klass.__name__}.__init__ is a {type(own).__name__}, no plain "
                "method: its parameters cannot be read."
            )
        walked.append((klass, own))
        if own is not None and not _accepts_var_keyword(own):
            break
    return walked


# ---------------------------------------------------------------------------
# The base constructor call: which names a class binds itself
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _Call:
    """One ``super().__init__(...)`` call of a constructor."""

    bound: frozenset[str]  # names it binds by keyword
    forwards: bool  # passes the constructor's own ``**kwargs`` on
    opaque: bool  # unpacks a mapping that is not written out in the call


_Verdict = Literal["free", "fixed", "open"]


def _verdict(calls: list[_Call] | None, name: str) -> _Verdict:
    """What a constructor's base calls settle for the parameter ``name`` of a class behind it.

    ``"free"``: every call passes the caller's keywords on and leaves the name
    unbound, so a caller can set it. ``"fixed"``: the source decides that a
    caller cannot, because every call binds the name or keeps the keywords to
    itself. ``"open"``: anything else, which is reported instead of guessed:
    the calls were not read, there is none, they disagree, or one of them
    unpacks a mapping the source does not show.
    """
    if calls is None:
        return "open"
    verdicts: set[_Verdict] = set()
    for call in calls:
        if name in call.bound:
            verdicts.add("fixed")
        elif call.opaque:
            verdicts.add("open")
        else:
            verdicts.add("free" if call.forwards else "fixed")
    return verdicts.pop() if len(verdicts) == 1 else "open"


_NESTED_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)


def _own_scope_nodes(node: ast.AST) -> Iterator[ast.AST]:
    """The nodes below ``node`` in source order, without the bodies of scopes nested in it."""
    for child in ast.iter_child_nodes(node):
        yield child
        if not isinstance(child, _NESTED_SCOPES):
            yield from _own_scope_nodes(child)


def _named_object(node: ast.AST, function: Any) -> Any:
    """The object a plain name stands for where ``function`` runs, or ``None``."""
    if not isinstance(node, ast.Name):
        return None
    try:
        scope = inspect.getclosurevars(function)
    except TypeError:
        return None
    return scope.nonlocals.get(node.id, scope.globals.get(node.id))


def _binds_anew(function_node: ast.AST, names: set[str]) -> bool:
    """Whether the text of a constructor gives one of ``names`` another meaning.

    The reader takes a few names at their word: the receiver, the
    constructor's own ``*args`` and ``super``. That holds only while the
    constructor does not bind them itself: by an assignment, a ``del``, a loop
    or ``with`` target, an import, a ``def`` or ``class``, an ``except``
    clause, a ``match`` capture, or a ``nonlocal`` in a scope nested in it.
    Nested scopes are searched as well, which errs on the side of a report.
    """
    for node in ast.walk(function_node):
        bound: tuple[Any, ...]
        if isinstance(node, ast.Name):
            bound = () if isinstance(node.ctx, ast.Load) else (node.id,)
        elif isinstance(node, ast.alias):
            bound = (node.asname or node.name.partition(".")[0],)
        else:
            bound = (
                getattr(node, "name", None),  # def, class, except, match capture
                getattr(node, "rest", None),  # the rest of a match mapping
                *getattr(node, "names", ()),  # global, nonlocal
            )
        if not names.isdisjoint(bound):
            return True
    return False


def _is_the_builtin(function: Any, name: str) -> bool:
    """Whether ``name`` in the body of ``function`` can only be the builtin of that name.

    It is not when the function has the name as a local (a parameter counts),
    or when an enclosing function or the module defines it.
    """
    code = getattr(function, "__code__", None)
    module_names = getattr(function, "__globals__", None)
    if code is None or module_names is None:
        return False
    own_names = (*code.co_varnames, *code.co_cellvars, *code.co_freevars)
    return name not in own_names and name not in module_names


def _written_in(function: Any) -> Any:
    """The class ``function`` was written in, where a ``super()`` without arguments starts.

    ``None`` when the function has no such ``super()``. A constructor a class
    borrows (``__init__ = Base.__init__``) starts behind the class it was
    written in, not behind the borrower.
    """
    code = getattr(function, "__code__", None)
    if code is None or "__class__" not in code.co_freevars:
        return None
    return function.__closure__[code.co_freevars.index("__class__")].cell_contents


def _base_calls(init: Any, klass: type) -> list[_Call] | None:
    """The ``super().__init__(...)`` calls of ``init``, the constructor of ``klass``.

    One form of call is read: ``super().__init__(...)``, also written as
    ``super(klass, self).__init__(...)``, with keyword arguments, mappings
    unpacked with ``**`` and, at most, the constructor's own ``*args``. Those
    are empty: a node is built from keywords, and no call read here passes a
    position on.

    ``None`` when the source cannot be read, and when the constructor names an
    ``__init__`` in any other way: a base called by name, ``super`` anchored on
    another class, a positional argument, a constructor kept under another
    name or named in a string (``getattr(super(), "__init__")``), or any
    mention inside a function or class defined in the constructor, where the
    text does not say whether and when it runs. ``None`` as well when a name
    the call is read by does not mean what it says: the constructor binds its
    receiver, its own ``*args`` or ``super`` anew, ``super`` is a parameter or
    a name of the module or of an enclosing function, or the constructor was
    written in another class than ``klass``. What such a constructor passes
    behind its class is not guessed.
    """
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(init)))
    except (OSError, TypeError, SyntaxError):
        return None
    if not tree.body or not isinstance(
        tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)
    ):
        return None
    function_node = tree.body[0]

    function = inspect.unwrap(init)
    parameters = list(inspect.signature(function).parameters.values())
    receiver = parameters[0].name if parameters else None
    own_star = next(
        (p.name for p in parameters if p.kind is inspect.Parameter.VAR_POSITIONAL),
        None,
    )
    own_kwargs = next(
        (p.name for p in parameters if p.kind is inspect.Parameter.VAR_KEYWORD),
        None,
    )
    taken_at_their_word = {"super", *filter(None, (receiver, own_star))}
    if _binds_anew(function_node, taken_at_their_word) or not _is_the_builtin(
        function, "super"
    ):
        return None

    def is_own_super(node: ast.AST) -> bool:
        """Whether ``node`` is ``super()`` or ``super(klass, <receiver>)``."""
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "super"
            and not node.keywords
        ):
            return False
        if not node.args:
            return _written_in(function) is klass
        if len(node.args) != 2:
            return False
        anchor, instance = node.args
        return (
            isinstance(anchor, ast.Name)
            and _named_object(anchor, function) is klass
            and not _binds_anew(function_node, {anchor.id})
            and isinstance(instance, ast.Name)
            and instance.id == receiver
        )

    def is_own_star(node: ast.AST) -> bool:
        """Whether ``node`` is the constructor's own ``*args``, passed on."""
        return (
            isinstance(node, ast.Starred)
            and isinstance(node.value, ast.Name)
            and node.value.id == own_star
        )

    # Only a call at the constructor's own level is read. Every mention of an
    # ``__init__`` is looked up, those in nested scopes too, where none is.
    call_of = {
        id(node.func): node
        for node in _own_scope_nodes(function_node)
        if isinstance(node, ast.Call)
    }
    found: list[_Call] = []
    for node in ast.walk(function_node):
        if isinstance(node, ast.Constant) and node.value == "__init__":
            return None
        if isinstance(node, ast.Name) and node.id == "__init__":
            return None  # a constructor bound to a name elsewhere
        if not (isinstance(node, ast.Attribute) and node.attr == "__init__"):
            continue
        call = call_of.get(id(node))
        if (
            call is None
            or not is_own_super(node.value)
            or not all(is_own_star(arg) for arg in call.args)
        ):
            return None
        bound: set[str] = set()
        forwards = opaque = False
        for keyword in call.keywords:
            if keyword.arg is not None:
                bound.add(keyword.arg)
                continue
            keys, passes_own, hidden = _unpacked_keywords(keyword.value, own_kwargs)
            bound |= keys
            forwards = forwards or passes_own
            opaque = opaque or hidden
        found.append(_Call(bound=frozenset(bound), forwards=forwards, opaque=opaque))
    return found


def _unpacked_keywords(
    node: ast.AST, own_kwargs: str | None
) -> tuple[set[str], bool, bool]:
    """What a ``**value`` in a call passes: its written-out keys, and two flags.

    The first flag says that the value is the constructor's own ``**kwargs``,
    the second that it is something the source does not settle. One mapping is
    read: the literal with its keys written out flat, ``{"a": 1}``. Anything
    else is not. That includes a call such as ``dict(a=1)``, since what the
    name stands for is not the text's to say, and a mapping with another one
    spread inside it: there the order decides which key wins
    (``{"a": 1, **kwargs}`` leaves ``a`` to the caller, ``{**kwargs, "a": 1}``
    does not), and that is not guessed.
    """
    if isinstance(node, ast.Name) and node.id == own_kwargs:
        return set(), True, False
    if not isinstance(node, ast.Dict):
        return set(), False, True
    written: set[str] = set()
    for key in node.keys:
        # A key that is no text stands for a spread or a computed key.
        if not (isinstance(key, ast.Constant) and isinstance(key.value, str)):
            return set(), False, True
        written.add(key.value)
    return written, False, False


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
                    raise HparamDeclarationError(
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


def _validate_declaration_shapes(classes: list[type]) -> None:
    """``HPARAM_SPECS`` and ``HPARAM_EXCLUDE`` of each class must have the shape they are read in.

    A declaration of another shape would otherwise fail somewhere inside the
    derivation with an error that reads like a class that cannot be described,
    which ``emit_metadata`` skips unless it runs with ``--strict``.
    """
    for klass in classes:
        specs = klass.__dict__.get("HPARAM_SPECS")
        if specs is not None and not isinstance(specs, ABCMapping):
            raise HparamDeclarationError(
                f"{klass.__name__}.HPARAM_SPECS has to be a mapping from a parameter "
                f"name to its fields, not a {type(specs).__name__}."
            )
        for name, fields in (specs or {}).items():
            if not isinstance(fields, ABCMapping):
                raise HparamDeclarationError(
                    f"{klass.__name__}.HPARAM_SPECS[{name!r}] has to be a mapping with "
                    f"keys from {sorted(_ALLOWED_SPEC_KEYS)}, not a "
                    f"{type(fields).__name__}."
                )
        exclude = klass.__dict__.get("HPARAM_EXCLUDE")
        if exclude is not None and not (
            isinstance(exclude, (set, frozenset, list, tuple))
            and all(isinstance(name, str) for name in exclude)
        ):
            raise HparamDeclarationError(
                f"{klass.__name__}.HPARAM_EXCLUDE has to be a set, list or tuple of "
                f"parameter names, not {exclude!r}."
            )


def _validate_declared_names(classes: list[type], declared_names: set[str]) -> None:
    """A name in a class's own ``HPARAM_SPECS`` or ``HPARAM_EXCLUDE`` must be a parameter of its chain.

    A misspelt ``HPARAM_EXCLUDE`` name would otherwise leave the parameter it
    was meant to hide on offer without a word.
    """
    for klass in classes:
        for attribute in ("HPARAM_SPECS", "HPARAM_EXCLUDE"):
            for name in klass.__dict__.get(attribute) or ():
                if name not in declared_names:
                    raise HparamDeclarationError(
                        f"{klass.__name__}.{attribute} names {name!r}, which no class "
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
    """Whether ``annotation`` admits ``None``: ``Any``, ``None``, a ``Literal`` with it, a union with such a member."""
    unwrapped = _unwrap_annotated(annotation)
    if unwrapped is Any or unwrapped is type(None):
        return True
    members = _is_union(unwrapped)
    if members is not None:
        return any(_allows_none(member) for member in members)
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
    if len(enum_members) == 1 and set(real) == {enum_members[0], str}:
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
    built from keywords. So is a parameter of a base class that the
    ``super().__init__`` calls in front of it neither clearly pass on nor
    clearly bind, or that is reached in any other way (see ``_base_calls``
    and ``_verdict``): it is never offered on a guess.

    Raises :class:`HparamDeclarationError` when ``HPARAM_SPECS`` or
    ``HPARAM_EXCLUDE`` of a class in the chain has another shape than the
    one it is read in, names a parameter no constructor of the chain takes,
    leaves out a parameter a caller has to pass, or sets something no spec
    can hold, and ``TypeError`` for a constructor that is no plain method.

    Returns the specs in signature order (the leaf class's own parameters
    first) and the names of parameters no :class:`HparamSpec` could be built
    for, even as ``json``.
    """
    from cuvis_ai_core.node.node import Node  # local: keep this module torch-free

    walked = _walk_classes(node_class, stop_at=Node)
    classes = [klass for klass, _ in walked]
    inits = [(klass, init) for klass, init in walked if init is not None]
    _validate_declaration_shapes(classes)
    excluded = _united_exclude(classes)

    # Every parameter a constructor of the chain declares, before anything is
    # taken away: the names an HPARAM_SPECS or HPARAM_EXCLUDE entry may target
    # (an entry for a name that is excluded or fixed further up is dropped
    # silently, not an error).
    declared = {klass: _declared_parameters(init) for klass, init in inits}
    declared_names = {p.name for params in declared.values() for p in params}
    _validate_declared_names(classes, declared_names)

    # A constructor's super().__init__ call decides what a caller can still
    # set behind its class: a name it binds cannot be passed a second time,
    # and nothing arrives when it keeps **kwargs to itself. That holds for
    # every class behind the call, not only for the next one.
    own_params = {klass: list(params) for klass, params in declared.items()}
    # In the order met; reported below. The first declaration met decides
    # whether the name has a default.
    unsure: dict[str, inspect.Parameter] = {}
    for index, (klass, init) in enumerate(walked):
        behind = [later for later, _ in walked[index + 1 :] if later in own_params]
        if init is None or not behind:
            continue
        calls = _base_calls(init, klass)
        receiver = _keyword_receiver(init)
        for later in behind:
            kept = []
            for param in own_params[later]:
                verdict = _verdict(calls, param.name)
                if verdict == "free" and param.name == receiver:
                    # The keyword never gets past this constructor: it is taken
                    # for the receiver, which already has its value.
                    verdict = "open"
                if verdict == "free":
                    kept.append(param)
                elif verdict == "open":
                    unsure.setdefault(param.name, param)
            own_params[later] = kept

    # Signature order, leaf first. On a repeated name the subclass's own
    # declaration is the one a caller reaches, so it is the one described.
    offered: dict[str, tuple[type, Any, inspect.Parameter]] = {}
    reached: set[str] = set()
    for klass, init in inits:
        for param in own_params[klass]:
            if param.name in reached:
                continue
            reached.add(param.name)
            if param.name not in excluded:
                offered[param.name] = (klass, init, param)
            elif param.default is inspect.Parameter.empty:
                raise HparamDeclarationError(
                    f"{node_class.__name__} leaves out {param.name!r} with "
                    f"HPARAM_EXCLUDE, but {klass.__name__}.__init__ gives it no "
                    "default: a node is built from keywords, so nobody could pass it."
                )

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
    # one nothing can describe, unless a nearer class declares it: that
    # declaration is the one a caller reaches, offered or excluded (an excluded
    # one has a default, or the loop above raised). HPARAM_EXCLUDE silences the
    # report only for a parameter with a default: a required one that nobody can
    # pass would make every node built from the specs fail.
    not_described.extend(
        name
        for name, param in unsure.items()
        if name not in reached
        and (name not in excluded or param.default is inspect.Parameter.empty)
    )

    return DerivedHparams(specs=specs, not_described=tuple(not_described))


_CHOICE_TYPES: dict[str, tuple[type, ...]] = {
    "str": (str,),
    "int": (int,),
    "float": (int, float),
}


def _takes_choice(spec: HparamSpec, choice: Any) -> bool:
    """Whether the parameter behind ``spec`` takes ``choice`` as a value.

    A client passes the choice it picked to the constructor as it is, so a
    declared choice has to be a value of the parameter's own type, and for a
    parameter that is an enum already, one of its own choices.
    """
    if spec.type == "enum":
        return any(
            type(choice) is type(own) and choice == own for own in spec.choices or ()
        )
    return isinstance(choice, _CHOICE_TYPES[spec.type]) and not isinstance(choice, bool)


def _apply_override(
    spec: HparamSpec, override: dict[str, Any], name: str, klass: type
) -> HparamSpec:
    """Apply a merged ``HPARAM_SPECS`` entry on top of a derived spec.

    Raises :class:`HparamDeclarationError` when the entry cannot hold: a
    ``choices`` override on a type that can never take choices (``bool``,
    ``json``), a choice the parameter itself does not take (a string for an
    ``int``, a value outside a ``Literal``), or a combination of bounds,
    choices and default the schema refuses (an inverted range, a default
    outside the narrowed bounds, a default that is none of the choices). All
    are mistakes in the declaration, not parameters this module cannot
    describe.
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
        if spec.type in ("enum", *_CHOICE_TYPES):
            if not isinstance(choices, (list, tuple)):
                raise HparamDeclarationError(
                    f"{klass.__name__}.HPARAM_SPECS[{name!r}] gives 'choices' as "
                    f"{type(choices).__name__}; write a list, whose order is published."
                )
            for choice in choices:
                if not _takes_choice(spec, choice):
                    raise HparamDeclarationError(
                        f"{klass.__name__}.HPARAM_SPECS[{name!r}] offers the choice "
                        f"{choice!r}, which the parameter does not take."
                    )
            data["type"] = "enum"
            data["choices"] = choices
        else:
            raise HparamDeclarationError(
                f"{klass.__name__}.HPARAM_SPECS[{name!r}] sets 'choices' on a "
                f"{spec.type!r} parameter; only 'str', 'int', 'float' and 'enum' "
                "accept choices."
            )
    try:
        return HparamSpec(**data)
    except (ValueError, TypeError) as error:
        reason = next(
            (line.strip() for line in str(error).splitlines()[1:]), str(error)
        )
        raise HparamDeclarationError(
            f"{klass.__name__}.HPARAM_SPECS[{name!r}] does not fit the parameter: "
            f"{reason}"
        ) from error


__all__ = [
    "DerivedHparams",
    "HparamDeclarationError",
    "derive_hparam_specs",
    "doc_summary_for",
]
