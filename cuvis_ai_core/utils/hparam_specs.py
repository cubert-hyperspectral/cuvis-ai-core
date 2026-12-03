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
    first_para = doc.split("\n\n", 1)[0]
    return " ".join(first_para.split())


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
            names_part, _, _ = stripped.partition(":")
            names_part = names_part.strip()
            if not _NAME_LIST_RE.match(names_part):
                # Not actually a "name : type" header; treat defensively as
                # the start of the next top-level section and stop.
                break
            flush()
            current_names = [n.strip() for n in names_part.split(",")]
            body_lines = []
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
    """``init``'s own declared parameters (never ``self``, ``*args``, ``**kwargs``)."""
    try:
        signature = inspect.signature(init)
    except (TypeError, ValueError):
        return []
    return [
        p
        for name, p in signature.parameters.items()
        if name != "self"
        and p.kind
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
# super().__init__(...) parsing: which names a class fixes explicitly
# ---------------------------------------------------------------------------
def _explicit_super_kwargs(init: Any, next_params: list[str]) -> set[str]:
    """Names ``init``'s own source fixes explicitly in a ``super().__init__`` call.

    Recognises ``super().__init__(...)``, ``super(Cls, self).__init__(...)``
    and ``Base.__init__(self, ...)``. A keyword argument names itself; a
    positional argument maps by position onto ``next_params`` (the next
    class's own declared parameters), skipping ``self`` for the
    ``Base.__init__(self, ...)`` spelling. Returns an empty set when the
    source is unavailable or unparsable: nothing is excluded this way then.
    """
    try:
        source = textwrap.dedent(inspect.getsource(init))
    except (OSError, TypeError):
        return set()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()

    fixed: set[str] = set()

    def is_super_or_base_call(value: ast.AST) -> tuple[bool, bool]:
        """Returns (matched, is_bare_base_form)."""
        if (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Name)
            and value.func.id == "super"
        ):
            return True, False
        if isinstance(value, ast.Name):
            return True, True
        return False, False

    class Visitor(ast.NodeVisitor):
        """Walks ``init``'s AST, recording names fixed by a base-``__init__`` call."""

        def visit_Call(self, node: ast.Call) -> None:  # noqa: N802
            """Record the names an ``__init__``-calling expression fixes explicitly."""
            if isinstance(node.func, ast.Attribute) and node.func.attr == "__init__":
                matched, is_bare_base = is_super_or_base_call(node.func.value)
                if matched:
                    offset = (
                        1 if is_bare_base else 0
                    )  # Base.__init__(self, ...) skips self
                    for position, arg in enumerate(node.args[offset:]):
                        if isinstance(arg, ast.Starred):
                            continue
                        if position < len(next_params):
                            fixed.add(next_params[position])
                    for kw in node.keywords:
                        if kw.arg is not None:
                            fixed.add(kw.arg)
            self.generic_visit(node)

    Visitor().visit(tree)
    return fixed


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
    return inner


def _resolve_type(annotation: Any) -> _TypeResolution:  # noqa: PLR0911
    """Resolve an annotation (already unwrapped of ``Annotated``) to a ``_TypeResolution``."""
    annotation = _unwrap_annotated(annotation)

    if annotation is Any or annotation is inspect.Parameter.empty:
        return _TypeResolution(kind="json")
    if annotation is type(None):
        return _TypeResolution(kind="json")

    origin = get_origin(annotation)

    if origin is Literal:
        args = get_args(annotation)
        has_none = None in args
        classified = _literal_kind(tuple(a for a in args if a is not None))
        if classified is None:
            return _TypeResolution(kind="json" if has_none else "unsupported")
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
            else _TypeResolution(kind="unsupported")
        )

    if origin in (list, ABCSequence, ABCIterable) or annotation in (
        list,
        ABCSequence,
        ABCIterable,
    ):
        args = get_args(annotation)
        item_annotation = args[0] if args else Any
        inner = _resolve_list_item(item_annotation)
        if inner is None:
            return _TypeResolution(
                kind="unsupported"
                if _resolve_type(item_annotation).kind == "unsupported"
                else "json"
            )
        return _TypeResolution(kind=inner.kind, choices=inner.choices, is_list=True)

    if annotation is tuple or origin is tuple:
        args = get_args(annotation)
        if len(args) == 2 and args[1] is Ellipsis:
            inner = _resolve_list_item(args[0])
            if inner is None:
                return _TypeResolution(
                    kind="unsupported"
                    if _resolve_type(args[0]).kind == "unsupported"
                    else "json"
                )
            return _TypeResolution(kind=inner.kind, choices=inner.choices, is_list=True)
        if args and all(a == args[0] for a in args):
            inner = _resolve_list_item(args[0])
            if inner is None:
                return _TypeResolution(
                    kind="unsupported"
                    if _resolve_type(args[0]).kind == "unsupported"
                    else "json"
                )
            return _TypeResolution(
                kind=inner.kind,
                choices=inner.choices,
                is_list=True,
                list_note=f"Exactly {len(args)} values.",
            )
        return _TypeResolution(kind="json")  # a bare or heterogeneous tuple

    if annotation is dict or origin is dict:
        return _TypeResolution(kind="json")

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
        return str(value)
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
        members = _is_union(_unwrap_annotated(annotation))
        if members is not None and type(None) in members:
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

    return _build_spec(
        resolution,
        required=required,
        default=default,
        nullable=nullable,
        description=full_description,
    )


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
    built from keywords.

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
    own_params = {klass: list(params) for klass, params in declared.items()}
    for index, (_, init) in enumerate(inits[:-1]):
        next_klass = inits[index + 1][0]
        fixed = _explicit_super_kwargs(init, [p.name for p in declared[next_klass]])
        for later_klass, _ in inits[index + 1 :]:
            own_params[later_klass] = [
                p for p in own_params[later_klass] if p.name not in fixed
            ]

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
