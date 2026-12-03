"""Tests for cuvis_ai_core.utils.hparam_specs: deriving HparamSpec from constructors."""

from __future__ import annotations

import subprocess
import sys
from enum import Enum
from pathlib import Path
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal, TypedDict

import pytest
from cuvis_ai_schemas.grpc.conversions import hparam_spec_to_proto
from cuvis_ai_schemas.plugin import HparamSpec

from cuvis_ai_core.utils.hparam_specs import (
    DerivedHparams,
    derive_hparam_specs,
    doc_summary_for,
)

if TYPE_CHECKING:
    # Only importable at type-check time: used to test the "unresolvable annotation" rule.
    from tests.utils._only_for_typing import GhostType  # noqa: F401


# ---------------------------------------------------------------------------
# Fixture classes. None of these are real cuvis-ai-core Node subclasses: the
# derivation walks plain __init__ signatures and MRO, stopping at Node, so a
# stand-in base plays the role of Node without importing torch.
# ---------------------------------------------------------------------------
class _StopBase:
    """Stands in for cuvis_ai_core.node.node.Node: the walk stops here.

    Node.__init__ itself takes ``**kwargs``, but it is excluded from the walk
    by name (it is the stop point, not a class the walk ever visits), so this
    stand-in takes none: that reproduces "never visited" without the
    production code needing to special-case a test fixture.
    """

    def __init__(self, *args: Any) -> None:
        pass


class Color(Enum):
    """Pick a colour.

    Attributes
    ----------
    RED : str
        The warm one.
    """

    RED = "red"
    GREEN = "green"


class BadEnum(Enum):
    """An enum whose member values are not JSON scalars."""

    A = object()
    B = object()


class Scalars(_StopBase):
    """Every scalar type rule in one constructor.

    Parameters
    ----------
    count : int
        How many items to keep.
    ratio : float
        A fraction between 0 and 1.
    mixed : int or float
        Either an int or a float; always reported as float.
    flag : bool
        Turns the thing on.
    label : str
        A free-form label.
    where : Path
        Where to read from.
    """

    def __init__(
        self,
        count: int = 3,
        ratio: float = 0.5,
        mixed: int | float = 1,
        flag: bool = True,
        label: str = "x",
        where: Path = Path("."),
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)


class Literals(_StopBase):
    """Literal-typed parameters.

    Args:
        mode: One of three fixed strings.
        level: One of three fixed numbers.
        active: A boolean literal, which is just bool.
    """

    def __init__(
        self,
        mode: Literal["fast", "slow", "auto"] = "auto",
        level: Literal[1, 2, 3] = 1,
        active: Literal[True, False] = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)


class EnumParam(_StopBase):
    """An Enum subclass parameter and a union with None.

    Args:
        color: The chosen colour.
        shade: Either a colour or None.
    """

    def __init__(
        self,
        color: Color = Color.RED,
        shade: Color | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)


class StrOrEnum(_StopBase):
    """A parameter typed as str or an Enum subclass.

    Args:
        value: Either a plain string or a Color.
    """

    def __init__(self, value: str | Color = "red", **kwargs: Any) -> None:
        super().__init__(**kwargs)


class Nullable(_StopBase):
    """An X | None parameter with no default.

    Args:
        maybe: An optional count with no default value.
    """

    def __init__(self, maybe: int | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class Lists(_StopBase):
    """Every list-shaped type rule.

    Args:
        items: A plain list of ints.
        seq: A sequence of strings.
        it: An iterable of floats.
        pair: Exactly 2 ints.
        many: A tuple of a repeated int.
        colors: A list of Color values.
    """

    def __init__(
        self,
        items: list[int] = (1, 2),  # type: ignore[assignment]
        seq: "list[str]" = (),  # type: ignore[assignment]
        it: list[float] = (),  # type: ignore[assignment]
        pair: tuple[int, int] = (1, 2),
        many: tuple[int, ...] = (1, 2, 3),
        colors: list[Color] = (),  # type: ignore[assignment]
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)


from collections.abc import Iterable, Sequence  # noqa: E402


class Lists2(_StopBase):
    """Sequence and Iterable spelled with the typing ABCs.

    Args:
        seq: A sequence of strings.
        it: An iterable of floats.
    """

    def __init__(
        self,
        seq: Sequence[str] = (),
        it: Iterable[float] = (),
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)


class JsonParams(_StopBase):
    """Parameters that only ``json`` can carry.

    Args:
        mapping: A free-form dict.
        nested: A nested list of lists.
        mixed_union: An int or a string, a mix json carries.
        anything: Anything at all.
    """

    def __init__(
        self,
        mapping: dict[str, int] = {},  # noqa: B006
        nested: list[list[int]] = (),  # type: ignore[assignment]
        mixed_union: int | str = 1,
        anything: Any = None,
        unannotated_dict=None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)


class _NotJSON:
    """A type JSON cannot carry, used only to type-hint a not-described param."""


class _AlsoNotJSON:
    """A second type JSON cannot carry, for a union of two not-JSON types."""


class NotDescribed(_StopBase):
    """Parameters nothing can describe.

    Args:
        model: A torch-like module (stands in for nn.Module).
        fn: A callable.
        strange: A union of two things, neither of which json carries.
    """

    def __init__(
        self,
        model: _NotJSON = None,  # type: ignore[assignment]
        fn: "callable" = None,  # type: ignore[assignment]
        strange: "_NotJSON | _AlsoNotJSON" = None,  # type: ignore[assignment]
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)


class Unannotated(_StopBase):
    """A parameter with no annotation at all.

    Args:
        guess: Takes the type of its scalar default.
    """

    def __init__(self, guess=7, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class UnresolvableAnnotation(_StopBase):
    """A parameter annotated with a name only imported under TYPE_CHECKING.

    Args:
        ghost: Cannot be resolved at runtime; falls back to its scalar default.
    """

    def __init__(self, ghost: "GhostType" = 5, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class Defaults(_StopBase):
    """Default conversion rules.

    Args:
        as_tuple: A tuple default, converted to a list.
        as_enum: An Enum member default, converted to its value.
        as_path: A Path default, converted to text.
        as_none: A None default with no annotation hint beyond nullability.
        required_one: No default at all.
    """

    def __init__(
        self,
        as_tuple: tuple[int, ...] = (1, 2, 3),
        as_enum: Color = Color.GREEN,
        as_path: Path = Path("a/b"),
        as_none: int | None = None,
        required_one: int = ...,  # placeholder, overridden below
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)


# inspect.signature reads a real "no default" only via Parameter.empty, which a
# plain def cannot spell for a non-last parameter; redefine with the real shape.
def _make_defaults_required():
    ns: dict[str, Any] = {}
    exec(
        "class _DefaultsReq(_StopBase):\n"
        "    '''Default conversion rules, with one required parameter.\n\n"
        "    Args:\n"
        "        as_tuple: A tuple default, converted to a list.\n"
        "        as_enum: An Enum member default, converted to its value.\n"
        "        as_path: A Path default, converted to text.\n"
        "        as_none: A None default with no default value.\n"
        "        required_one: No default at all.\n"
        "    '''\n"
        "    def __init__(self, required_one: int, as_tuple: tuple = (1, 2, 3),\n"
        "                 as_enum: Color = Color.GREEN, as_path: Path = Path('a/b'),\n"
        "                 as_none: int | None = None, **kwargs):\n"
        "        super().__init__(**kwargs)\n",
        {"_StopBase": _StopBase, "Color": Color, "Path": Path},
        ns,
    )
    return ns["_DefaultsReq"]


DefaultsReq = _make_defaults_required()


class NonFiniteDefault(_StopBase):
    """A float parameter whose default is not finite.

    Args:
        value: Not a finite number.
    """

    def __init__(self, value: float = float("nan"), **kwargs: Any) -> None:
        super().__init__(**kwargs)


# ---------------------------------------------------------------------------
# Base class walk fixtures
# ---------------------------------------------------------------------------
class WalkBase(_StopBase):
    """A base in the middle of the walk.

    Args:
        base_a: Inherited unless excluded or fixed by a subclass.
        base_b: Always inherited.
    """

    def __init__(self, base_a: int = 1, base_b: int = 2, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class WalkMid(WalkBase):
    """A middle class that fixes one base parameter explicitly (keyword).

    Args:
        mid_only: Only this class declares it.
    """

    def __init__(self, mid_only: int = 9, **kwargs: Any) -> None:
        super().__init__(base_a=100, **kwargs)


class WalkSub(WalkMid):
    """The leaf class of the walk.

    Args:
        sub_only: Only this class declares it.
    """

    def __init__(self, sub_only: int = 0, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class PositionalFix(WalkBase):
    """Fixes a base parameter by position instead of keyword.

    Args:
        p_only: Only this class declares it.
    """

    def __init__(self, p_only: int = 0, *args: Any, **kwargs: Any) -> None:
        # Positional form: 100 maps onto WalkBase's first parameter, base_a.
        super().__init__(100, **kwargs)


class KwargsOnlySub(WalkBase):
    """A subclass whose own __init__ only has **kwargs: contributes nothing new."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class NoKwargsBase:
    """A base whose __init__ accepts no **kwargs: the walk stops after it."""

    def __init__(self, fixed_thing: int = 1) -> None:
        pass


class StopsAtNoKwargs(NoKwargsBase):
    """A subclass of a base with no **kwargs.

    Args:
        own_thing: Declared here.
    """

    def __init__(self, own_thing: int = 1, **kwargs: Any) -> None:
        # NoKwargsBase.__init__ takes no **kwargs: what a caller passes arrives
        # there and travels no further, so the walk ends with that class.
        super().__init__(**kwargs)


class ExcludeAndSpecs(_StopBase):
    """Exercises HPARAM_EXCLUDE and HPARAM_SPECS.

    Args:
        hidden: Excluded via HPARAM_EXCLUDE.
        tuned: Gets min/max/choices/description from HPARAM_SPECS.
        promoted: A str promoted to enum via choices.
    """

    HPARAM_EXCLUDE = ("hidden",)
    HPARAM_SPECS = {
        "tuned": {"min": 0, "max": 10, "description": "Overridden description."},
        "promoted": {"choices": ["a", "b"]},
    }

    def __init__(
        self,
        hidden: int = 1,
        tuned: int = 5,
        promoted: str = "a",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)


class ExcludeAndSpecsSub(ExcludeAndSpecs):
    """Merges HPARAM_SPECS with the base, field by field.

    Args:
        extra: A new parameter on the subclass.
    """

    HPARAM_EXCLUDE = ("extra_hidden",)
    HPARAM_SPECS = {"tuned": {"max": 20}}

    def __init__(self, extra: int = 1, extra_hidden: int = 1, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class UnknownSpecName(_StopBase):
    """HPARAM_SPECS names a parameter nothing in the chain takes."""

    HPARAM_SPECS = {"nope": {"min": 0}}

    def __init__(self, real: int = 1, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class UnknownSpecKey(_StopBase):
    """HPARAM_SPECS uses a key the merge does not recognise."""

    HPARAM_SPECS = {"real": {"bogus_key": 1}}

    def __init__(self, real: int = 1, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class OverrideChoicesOnBool(_StopBase):
    """HPARAM_SPECS sets 'choices' on a bool parameter: not promotable to enum."""

    HPARAM_SPECS = {"flag": {"choices": [True, False]}}

    def __init__(self, flag: bool = True, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class DocstringOnly(_StopBase):
    """Numpy-style class docstring only (no __init__ docstring).

    Parameters
    ----------
    alpha : float
        The class-level description.
    """

    def __init__(self, alpha: float = 1.0, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class InitWinsDocstring(_StopBase):
    """Class docstring description for beta.

    Parameters
    ----------
    beta : float
        The class-level description, overridden by __init__.
    """

    def __init__(self, beta: float = 1.0, **kwargs: Any) -> None:
        """Construct it.

        Args:
            beta: The __init__ description wins.
        """
        super().__init__(**kwargs)


class GoogleCombinedArgs(_StopBase):
    """Google-style combined name list.

    Args:
        a, b: Shared description for both.
    """

    def __init__(self, a: int = 1, b: int = 2, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class SignatureOrder(WalkBase):
    """Checks that derived specs preserve signature order across bases.

    Args:
        own_first: Declared on this class.
        own_second: Declared on this class, after own_first.
    """

    def __init__(self, own_first: int = 1, own_second: int = 2, **kwargs: Any) -> None:
        super().__init__(base_a=1, **kwargs)
        # base_a is fixed explicitly and excluded; base_b is still inherited
        # from WalkBase in signature order after the subclass's own params.


class SignatureOrderSub(WalkBase):
    def __init__(self, own_first: int = 1, own_second: int = 2, **kwargs: Any) -> None:
        super().__init__(**kwargs)


# ---------------------------------------------------------------------------
# Scalar type rules
# ---------------------------------------------------------------------------
def test_scalar_type_rules():
    derived = derive_hparam_specs(Scalars)
    assert derived.not_described == ()
    assert derived.specs == {
        "count": HparamSpec(
            type="int", default=3, description="How many items to keep."
        ),
        "ratio": HparamSpec(
            type="float", default=0.5, description="A fraction between 0 and 1."
        ),
        "mixed": HparamSpec(
            type="float",
            default=1.0,
            description="Either an int or a float; always reported as float.",
        ),
        "flag": HparamSpec(
            type="bool", default=True, description="Turns the thing on."
        ),
        "label": HparamSpec(type="str", default="x", description="A free-form label."),
        "where": HparamSpec(type="str", default=".", description="Where to read from."),
    }


def test_literal_type_rules():
    derived = derive_hparam_specs(Literals)
    assert derived.specs == {
        "mode": HparamSpec(
            type="enum",
            choices=["fast", "slow", "auto"],
            default="auto",
            description="One of three fixed strings.",
        ),
        "level": HparamSpec(
            type="enum",
            choices=[1, 2, 3],
            default=1,
            description="One of three fixed numbers.",
        ),
        "active": HparamSpec(
            type="bool",
            default=True,
            description="A boolean literal, which is just bool.",
        ),
    }


def test_enum_subclass_and_nullable_enum():
    derived = derive_hparam_specs(EnumParam)
    assert derived.specs == {
        "color": HparamSpec(
            type="enum",
            choices=["red", "green"],
            default="red",
            description="The chosen colour.",
        ),
        "shade": HparamSpec(
            type="enum",
            choices=["red", "green"],
            default=None,
            nullable=True,
            description="Either a colour or None.",
        ),
    }


def test_bad_enum_values_fall_back_to_json():
    class BadEnumParam(_StopBase):
        """Args:
        value: An enum whose values are not JSON scalars.
        """

        def __init__(self, value: BadEnum = BadEnum.A, **kwargs: Any) -> None:
            super().__init__(**kwargs)

    derived = derive_hparam_specs(BadEnumParam)
    assert derived.not_described == ("value",)


def test_str_or_enum_union():
    derived = derive_hparam_specs(StrOrEnum)
    assert derived.specs == {
        "value": HparamSpec(
            type="enum",
            choices=["red", "green"],
            default="red",
            description="Either a plain string or a Color.",
        ),
    }


def test_nullable_without_default():
    derived = derive_hparam_specs(Nullable)
    assert derived.specs == {
        "maybe": HparamSpec(
            type="int",
            nullable=True,
            default=None,
            description="An optional count with no default value.",
        ),
    }


# ---------------------------------------------------------------------------
# List-shaped types
# ---------------------------------------------------------------------------
def test_list_shaped_types():
    derived = derive_hparam_specs(Lists)
    assert derived.specs["items"] == HparamSpec(
        type="int", is_list=True, default=[1, 2], description="A plain list of ints."
    )
    assert derived.specs["seq"] == HparamSpec(
        type="str", is_list=True, default=[], description="A sequence of strings."
    )
    assert derived.specs["it"] == HparamSpec(
        type="float", is_list=True, default=[], description="An iterable of floats."
    )
    assert derived.specs["pair"] == HparamSpec(
        type="int",
        is_list=True,
        default=[1, 2],
        description="Exactly 2 ints. Exactly 2 values.",
    )
    assert derived.specs["many"] == HparamSpec(
        type="int",
        is_list=True,
        default=[1, 2, 3],
        description="A tuple of a repeated int.",
    )
    assert derived.specs["colors"] == HparamSpec(
        type="enum",
        is_list=True,
        choices=["red", "green"],
        default=[],
        description="A list of Color values.",
    )


def test_sequence_and_iterable_typing_abcs():
    derived = derive_hparam_specs(Lists2)
    assert derived.specs["seq"] == HparamSpec(
        type="str", is_list=True, default=[], description="A sequence of strings."
    )
    assert derived.specs["it"] == HparamSpec(
        type="float", is_list=True, default=[], description="An iterable of floats."
    )


# ---------------------------------------------------------------------------
# json type
# ---------------------------------------------------------------------------
def test_json_type_rules():
    derived = derive_hparam_specs(JsonParams)
    assert derived.specs["mapping"] == HparamSpec(
        type="json", default={}, description="A free-form dict."
    )
    assert derived.specs["nested"] == HparamSpec(
        type="json", default=[], description="A nested list of lists."
    )
    assert derived.specs["mixed_union"] == HparamSpec(
        type="json", default=1, description="An int or a string, a mix json carries."
    )
    assert derived.specs["anything"] == HparamSpec(
        type="json", default=None, nullable=True, description="Anything at all."
    )
    # Unannotated with a non-scalar default falls through to json, not required.
    assert derived.specs["unannotated_dict"] == HparamSpec(
        type="json", default=None, nullable=True, description=""
    )


def test_heterogeneous_fixed_tuple_is_json():
    """A fixed-arity tuple whose element types differ is not list-like: json."""

    class HeteroTuple(_StopBase):
        """Args:
        pair: An int and a str, not a repeated type.
        """

        def __init__(self, pair: tuple[int, str] = (1, "x"), **kwargs: Any) -> None:
            super().__init__(**kwargs)

    derived = derive_hparam_specs(HeteroTuple)
    assert derived.specs["pair"] == HparamSpec(
        type="json",
        default=[1, "x"],
        description="An int and a str, not a repeated type.",
    )


def test_unannotated_with_scalar_default():
    derived = derive_hparam_specs(Unannotated)
    assert derived.specs == {
        "guess": HparamSpec(
            type="int", default=7, description="Takes the type of its scalar default."
        ),
    }


def test_unresolvable_annotation_falls_back_to_scalar_default():
    derived = derive_hparam_specs(UnresolvableAnnotation)
    assert derived.specs == {
        "ghost": HparamSpec(
            type="int",
            default=5,
            description="Cannot be resolved at runtime; falls back to its scalar default.",
        ),
    }


# ---------------------------------------------------------------------------
# Not described
# ---------------------------------------------------------------------------
def test_not_described_tensor_and_callable():
    derived = derive_hparam_specs(NotDescribed)
    assert set(derived.not_described) == {"model", "fn", "strange"}
    assert derived.specs == {}


def test_union_mixing_not_json_with_json_able_is_json():
    class MixedNotJson(_StopBase):
        """Args:
        value: A not-JSON type mixed with int: json carries it.
        """

        def __init__(self, value: "_NotJSON | int" = 1, **kwargs: Any) -> None:
            super().__init__(**kwargs)

    derived = derive_hparam_specs(MixedNotJson)
    assert derived.specs == {
        "value": HparamSpec(
            type="json",
            default=1,
            description="A not-JSON type mixed with int: json carries it.",
        ),
    }


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
def test_default_conversions():
    derived = derive_hparam_specs(Defaults)
    assert derived.specs["as_tuple"] == HparamSpec(
        type="int",
        is_list=True,
        default=[1, 2, 3],
        description="A tuple default, converted to a list.",
    )
    assert derived.specs["as_enum"] == HparamSpec(
        type="enum",
        choices=["red", "green"],
        default="green",
        description="An Enum member default, converted to its value.",
    )
    # The same text on every platform: a manifest written on Windows has to
    # pass the drift check on Linux, so the separator is always "/".
    assert derived.specs["as_path"] == HparamSpec(
        type="str",
        default="a/b",
        description="A Path default, converted to text.",
    )
    assert derived.specs["as_none"] == HparamSpec(
        type="int",
        nullable=True,
        default=None,
        description="A None default with no annotation hint beyond nullability.",
    )


def test_required_parameter_has_no_default():
    derived = derive_hparam_specs(DefaultsReq)
    assert derived.specs["required_one"] == HparamSpec(
        type="int", required=True, description="No default at all."
    )


def test_non_finite_default_falls_back_to_json_or_not_described():
    derived = derive_hparam_specs(NonFiniteDefault)
    # float refuses NaN; json also refuses NaN (not a JSON value) -> not described.
    assert derived.not_described == ("value",)


# ---------------------------------------------------------------------------
# Base class walk
# ---------------------------------------------------------------------------
def test_base_class_walk_subclass_wins_and_inherits():
    derived = derive_hparam_specs(WalkSub)
    names = set(derived.specs)
    assert names == {"sub_only", "mid_only", "base_b"}
    # base_a is excluded: WalkMid's super().__init__ call fixes it explicitly.
    assert "base_a" not in names
    assert derived.specs["sub_only"] == HparamSpec(
        type="int", default=0, description="Only this class declares it."
    )
    assert derived.specs["mid_only"] == HparamSpec(
        type="int", default=9, description="Only this class declares it."
    )
    assert derived.specs["base_b"] == HparamSpec(
        type="int", default=2, description="Always inherited."
    )


def test_positional_super_call_excludes_base_param():
    derived = derive_hparam_specs(PositionalFix)
    # base_a is fixed positionally (100) and excluded; base_b is still inherited.
    assert set(derived.specs) == {"p_only", "base_b"}
    assert derived.specs["p_only"] == HparamSpec(
        type="int", default=0, description="Only this class declares it."
    )
    assert derived.specs["base_b"] == HparamSpec(
        type="int", default=2, description="Always inherited."
    )


def test_kwargs_only_subclass_contributes_nothing_new():
    derived = derive_hparam_specs(KwargsOnlySub)
    assert set(derived.specs) == {"base_a", "base_b"}
    assert derived.specs["base_a"] == HparamSpec(
        type="int",
        default=1,
        description="Inherited unless excluded or fixed by a subclass.",
    )
    assert derived.specs["base_b"] == HparamSpec(
        type="int", default=2, description="Always inherited."
    )


class BareBaseKeywordFix(WalkBase):
    """Fixes a base parameter via the bare Base.__init__(self, ...) spelling (keyword).

    Args:
        mid_only: Only this class declares it.
    """

    def __init__(self, mid_only: int = 9, **kwargs: Any) -> None:
        WalkBase.__init__(self, base_a=100, **kwargs)


class BareBasePositionalFix(WalkBase):
    """Fixes a base parameter via the bare Base.__init__(self, ...) spelling (positional).

    Args:
        p_only: Only this class declares it.
    """

    def __init__(self, p_only: int = 0, **kwargs: Any) -> None:
        # Positional form: 100 maps onto WalkBase's first parameter, base_a;
        # "self" is skipped before the positional offset is applied.
        WalkBase.__init__(self, 100, **kwargs)


def test_bare_base_init_keyword_form_excludes_fixed_param():
    derived = derive_hparam_specs(BareBaseKeywordFix)
    assert set(derived.specs) == {"mid_only", "base_b"}
    assert "base_a" not in derived.specs


def test_bare_base_init_positional_form_excludes_fixed_param():
    derived = derive_hparam_specs(BareBasePositionalFix)
    assert set(derived.specs) == {"p_only", "base_b"}
    assert "base_a" not in derived.specs


def test_stops_after_base_with_no_kwargs():
    derived = derive_hparam_specs(StopsAtNoKwargs)
    assert set(derived.specs) == {"own_thing", "fixed_thing"}
    assert derived.specs["own_thing"] == HparamSpec(
        type="int", default=1, description="Declared here."
    )
    assert derived.specs["fixed_thing"] == HparamSpec(
        type="int", default=1, description=""
    )


def test_signature_order_own_params_first_then_bases():
    derived = derive_hparam_specs(SignatureOrderSub)
    assert list(derived.specs) == ["own_first", "own_second", "base_a", "base_b"]


def test_signature_order_preserved_when_a_middle_base_param_is_excluded():
    """base_a is fixed explicitly (excluded), but that does not disturb where
    base_b lands in signature order: still right after the subclass's own
    parameters, same as when nothing is excluded."""
    derived = derive_hparam_specs(SignatureOrder)
    assert list(derived.specs) == ["own_first", "own_second", "base_b"]
    assert "base_a" not in derived.specs


# ---------------------------------------------------------------------------
# HPARAM_EXCLUDE / HPARAM_SPECS
# ---------------------------------------------------------------------------
def test_hparam_exclude_removes_a_parameter():
    derived = derive_hparam_specs(ExcludeAndSpecs)
    assert "hidden" not in derived.specs
    assert "hidden" not in derived.not_described


def test_hparam_specs_merge_and_promotion_to_enum():
    derived = derive_hparam_specs(ExcludeAndSpecs)
    assert derived.specs["tuned"] == HparamSpec(
        type="int", default=5, min=0, max=10, description="Overridden description."
    )
    assert derived.specs["promoted"] == HparamSpec(
        type="enum",
        choices=["a", "b"],
        default="a",
        description="A str promoted to enum via choices.",
    )


def test_hparam_specs_choices_on_a_list_parameter_make_it_an_enum_list():
    class ListChoices(_StopBase):
        HPARAM_SPECS = {"modes": {"choices": ["fast", "slow"]}}

        def __init__(self, modes: list[str] = ["fast"], **kwargs: Any) -> None:
            super().__init__(**kwargs)

    derived = derive_hparam_specs(ListChoices)
    assert derived.specs == {
        "modes": HparamSpec(
            type="enum", is_list=True, choices=["fast", "slow"], default=["fast"]
        )
    }


def test_hparam_specs_inherited_merge_field_by_field():
    derived = derive_hparam_specs(ExcludeAndSpecsSub)
    # tuned: base sets min/max/description, subclass overrides only max.
    assert derived.specs["tuned"] == HparamSpec(
        type="int", default=5, min=0, max=20, description="Overridden description."
    )
    assert "extra" in derived.specs
    assert "extra_hidden" not in derived.specs
    assert "extra_hidden" not in derived.not_described


def test_hparam_specs_subclass_none_clears_inherited_field():
    """Setting a field to None on a more-derived class clears it, rather than
    overwriting it with None: the merged spec falls back to having no bound
    there at all, distinct from overriding it with a new value."""

    class ClearedMin(ExcludeAndSpecs):
        HPARAM_SPECS = {"tuned": {"min": None}}

        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)

    derived = derive_hparam_specs(ClearedMin)
    # min is cleared (base set it to 0); max and description stay inherited.
    assert derived.specs["tuned"] == HparamSpec(
        type="int", default=5, max=10, description="Overridden description."
    )
    assert derived.specs["tuned"].min is None


def test_hparam_exclude_united_along_bases():
    assert set(derive_hparam_specs(ExcludeAndSpecsSub).specs) == {
        "promoted",
        "tuned",
        "extra",
    }


def test_dropped_inherited_hparam_specs_entry():
    class Dropped(ExcludeAndSpecs):
        """Drops 'tuned' by not offering it any more."""

        HPARAM_EXCLUDE = ("tuned",)

        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)

    derived = derive_hparam_specs(Dropped)
    assert "tuned" not in derived.specs
    assert "tuned" not in derived.not_described


def test_dropped_by_explicit_super_fix_with_hparam_specs_entry():
    """A name an HPARAM_SPECS entry targets, but the subclass fixes it explicitly
    in its own super().__init__ call, is dropped silently: not an error, and not
    reported through not_described either (same rule as the HPARAM_EXCLUDE case)."""

    class FixedWithSpec(WalkBase):
        HPARAM_SPECS = {"base_a": {"min": 0, "max": 5}}

        def __init__(self, **kwargs: Any) -> None:
            super().__init__(base_a=100, **kwargs)

    derived = derive_hparam_specs(FixedWithSpec)
    assert set(derived.specs) == {"base_b"}
    assert "base_a" not in derived.specs
    assert "base_a" not in derived.not_described


def test_unknown_spec_name_raises():
    with pytest.raises(ValueError, match="nope"):
        derive_hparam_specs(UnknownSpecName)


def test_unknown_spec_key_raises():
    with pytest.raises(ValueError, match="bogus_key"):
        derive_hparam_specs(UnknownSpecKey)


def test_choices_override_on_bool_raises():
    with pytest.raises(ValueError, match="'bool'"):
        derive_hparam_specs(OverrideChoicesOnBool)


class OverrideRefusedByBounds(_StopBase):
    """HPARAM_SPECS narrows min above the parameter's own default: schema refuses it."""

    HPARAM_SPECS = {"level": {"min": 5}}

    def __init__(self, level: int = 3, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class OverrideRefusedByChoiceMismatch(_StopBase):
    """HPARAM_SPECS promotes to enum while the existing default matches no choice."""

    HPARAM_SPECS = {"mode": {"choices": ["a", "b"]}}

    def __init__(self, mode: str = "zzz", **kwargs: Any) -> None:
        super().__init__(**kwargs)


def test_hparam_specs_override_refused_by_schema_is_not_described():
    """An HPARAM_SPECS override the schema refuses drops the parameter, no crash."""
    derived = derive_hparam_specs(OverrideRefusedByBounds)
    assert derived.not_described == ("level",)
    assert "level" not in derived.specs


def test_hparam_specs_override_choice_mismatch_is_not_described():
    derived = derive_hparam_specs(OverrideRefusedByChoiceMismatch)
    assert derived.not_described == ("mode",)
    assert "mode" not in derived.specs


# ---------------------------------------------------------------------------
# Constructor chains: a spec must name only what a caller can pass
# ---------------------------------------------------------------------------
class DeepBase(_StopBase):
    """The far end of a three-class chain.

    Args:
        deep_a: Fixed by a class two steps up.
        deep_b: Still offered.
    """

    def __init__(self, deep_a: int = 1, deep_b: int = 2, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class DeepMid(DeepBase):
    """Passes everything on."""

    def __init__(self, mid_only: int = 9, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class DeepLeafKeyword(DeepMid):
    """Fixes a parameter of the class two steps down, by keyword."""

    def __init__(self, leaf_only: int = 0, **kwargs: Any) -> None:
        super().__init__(deep_a=100, **kwargs)


class SharedNameBase(_StopBase):
    """Declares a name the class above it declares too."""

    def __init__(self, shared: int = 1, deep_b: int = 2, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class SharedNameMid(SharedNameBase):
    """Takes ``shared`` for itself and does not pass it on."""

    def __init__(self, shared: int = 5, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class SharedNameLeafPositional(SharedNameMid):
    """Fixes ``shared`` of the next class by position."""

    def __init__(self, leaf_only: int = 0, **kwargs: Any) -> None:
        super().__init__(7, **kwargs)


def _spec_defaults(derived: DerivedHparams) -> dict[str, Any]:
    """What a client writes for a node it adds: every default its specs name."""
    return {name: spec.default for name, spec in derived.specs.items()}


def test_keyword_fixed_two_classes_up_is_not_offered():
    derived = derive_hparam_specs(DeepLeafKeyword)
    assert list(derived.specs) == ["leaf_only", "mid_only", "deep_b"]
    # A second value for deep_a would reach DeepBase next to the fixed one.
    DeepLeafKeyword(**_spec_defaults(derived))


def test_positionally_fixed_name_is_not_offered_from_a_later_base():
    derived = derive_hparam_specs(SharedNameLeafPositional)
    assert list(derived.specs) == ["leaf_only", "deep_b"]
    SharedNameLeafPositional(**_spec_defaults(derived))


class RepeatBase(_StopBase):
    """Declares ``value`` with its own default.

    Args:
        value: The base's text.
        other: Only the base declares it.
    """

    def __init__(self, value: int = -1, other: int = 0, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class RepeatChild(RepeatBase):
    """Declares ``value`` again, with another type and default.

    Args:
        value: The subclass's text.
    """

    def __init__(self, value: float = 2.5, **kwargs: Any) -> None:
        super().__init__(**kwargs)


def test_subclass_declaration_wins_on_a_repeated_name():
    derived = derive_hparam_specs(RepeatChild)
    assert derived.specs == {
        "value": HparamSpec(
            type="float", default=2.5, description="The subclass's text."
        ),
        "other": HparamSpec(
            type="int", default=0, description="Only the base declares it."
        ),
    }


class InheritsNoKwargsConstructor(NoKwargsBase):
    """Has no ``__init__`` of its own; the inherited one takes no ``**kwargs``."""


def test_inherited_constructor_without_kwargs_is_described():
    derived = derive_hparam_specs(InheritsNoKwargsConstructor)
    assert derived.not_described == ()
    assert derived.specs == {"fixed_thing": HparamSpec(type="int", default=1)}


class ExcludeWithoutInit(WalkBase):
    """Carries both class attributes and no ``__init__`` of its own."""

    HPARAM_EXCLUDE = ("base_a",)
    HPARAM_SPECS = {"base_b": {"min": 0}}


class BelowExcludeWithoutInit(ExcludeWithoutInit):
    """A subclass of a class that only carries the two class attributes."""

    def __init__(self, own: int = 0, **kwargs: Any) -> None:
        super().__init__(**kwargs)


def test_exclude_and_specs_on_a_class_without_its_own_init_apply():
    derived = derive_hparam_specs(BelowExcludeWithoutInit)
    assert derived.specs == {
        "own": HparamSpec(type="int", default=0),
        "base_b": HparamSpec(
            type="int", default=2, min=0, description="Always inherited."
        ),
    }


def test_positional_only_parameter_is_not_described():
    """A node is built from keywords, so such a parameter cannot be set at all."""

    class PositionalOnly(_StopBase):
        def __init__(self, width: int = 3, /, height: int = 4, **kwargs: Any) -> None:
            super().__init__(**kwargs)

    derived = derive_hparam_specs(PositionalOnly)
    assert derived.not_described == ("width",)
    assert derived.specs == {"height": HparamSpec(type="int", default=4)}


# ---------------------------------------------------------------------------
# What a call to a constructor further down binds
# ---------------------------------------------------------------------------
class ThreeNames(_StopBase):
    """Three parameters a subclass can bind in its own call."""

    def __init__(self, a: int = 1, b: int = 2, c: int = 3, **kwargs: Any) -> None:
        super().__init__(**kwargs)


def test_starred_tuple_in_the_call_binds_one_name_per_item():
    class StarredTuple(ThreeNames):
        def __init__(self, own: int = 0, **kwargs: Any) -> None:
            super().__init__(*(10, 20), **kwargs)

    derived = derive_hparam_specs(StarredTuple)
    assert list(derived.specs) == ["own", "c"]
    StarredTuple(**_spec_defaults(derived))


def test_argument_behind_a_star_of_unknown_length_binds_every_later_name():
    """Where ``100`` lands depends on ``extra``, so none of the names is safe to offer."""

    class UnknownStar(ThreeNames):
        def __init__(self, extra: list = (), **kwargs: Any) -> None:
            super().__init__(*extra, 100, **kwargs)

    derived = derive_hparam_specs(UnknownStar)
    assert list(derived.specs) == ["extra"]
    UnknownStar(**_spec_defaults(derived))


def test_own_var_positional_passed_on_binds_nothing():
    """A node is built from keywords, so its own ``*args`` is empty."""

    class PassesArgsOn(ThreeNames):
        def __init__(self, own: int = 0, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)

    derived = derive_hparam_specs(PassesArgsOn)
    assert list(derived.specs) == ["own", "a", "b", "c"]
    PassesArgsOn(**_spec_defaults(derived))


def test_keywords_unpacked_from_a_written_out_mapping_are_bound():
    class UnpackedMapping(ThreeNames):
        def __init__(self, own: int = 0, **kwargs: Any) -> None:
            super().__init__(**{"a": 10}, **dict(b=20), **kwargs)

    derived = derive_hparam_specs(UnpackedMapping)
    assert list(derived.specs) == ["own", "c"]
    UnpackedMapping(**_spec_defaults(derived))


class NamedLeft(_StopBase):
    """The nearer of two bases."""

    def __init__(self, a: int = 1, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class NamedRight(_StopBase):
    """The farther of two bases."""

    def __init__(self, b: int = 2, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class CallsFartherBaseByName(NamedLeft, NamedRight):
    """Calls the farther base by name, with a positional argument."""

    def __init__(self, own: int = 0, **kwargs: Any) -> None:
        NamedLeft.__init__(self, **kwargs)
        NamedRight.__init__(self, 20)


def test_base_called_by_name_binds_that_class_parameter():
    derived = derive_hparam_specs(CallsFartherBaseByName)
    assert list(derived.specs) == ["own", "a"]
    CallsFartherBaseByName(**_spec_defaults(derived))


class _Helper:
    """No class of any chain: calling its ``__init__`` binds nothing."""

    def __init__(self, a: int = 0) -> None:
        self.a = a


def test_init_call_on_an_object_that_is_no_base_binds_nothing():
    class CallsHelper(ThreeNames):
        def __init__(self, own: int = 0, **kwargs: Any) -> None:
            helper = _Helper()
            helper.__init__(a=5)
            super().__init__(**kwargs)

    derived = derive_hparam_specs(CallsHelper)
    assert list(derived.specs) == ["own", "a", "b", "c"]


class ForwardsArgs(ThreeNames):
    """Takes nothing itself and passes ``*args`` on."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)


def test_forwarded_var_positional_holds_what_a_class_above_passes():
    """Only the entry point is built from keywords; a class above may pass positions."""

    class PassesPosition(ForwardsArgs):
        def __init__(self, own: int = 0, **kwargs: Any) -> None:
            super().__init__(10, **kwargs)

    derived = derive_hparam_specs(PassesPosition)
    assert list(derived.specs) == ["own"]
    PassesPosition(**_spec_defaults(derived))


class InheritsThreeNames(ThreeNames):
    """Defines no constructor: a call on it reaches the one of ``ThreeNames``."""


def test_base_called_by_name_that_inherits_its_constructor():
    class CallsInheriting(InheritsThreeNames):
        def __init__(self, own: int = 0, **kwargs: Any) -> None:
            InheritsThreeNames.__init__(self, a=10, **kwargs)

    derived = derive_hparam_specs(CallsInheriting)
    assert list(derived.specs) == ["own", "b", "c"]
    CallsInheriting(**_spec_defaults(derived))


def test_star_inside_a_starred_tuple_makes_its_length_unknown():
    class NestedStar(ThreeNames):
        def __init__(self, dims: list = (20, 30), **kwargs: Any) -> None:
            super().__init__(*(10, *dims), **kwargs)

    derived = derive_hparam_specs(NestedStar)
    assert list(derived.specs) == ["dims"]
    NestedStar(**_spec_defaults(derived))


def test_mapping_unpacked_inside_a_written_out_mapping_binds_its_keys():
    class NestedMapping(ThreeNames):
        def __init__(self, own: int = 0, **kwargs: Any) -> None:
            super().__init__(**{"a": 10, **{"b": 20}}, **kwargs)

    derived = derive_hparam_specs(NestedMapping)
    assert list(derived.specs) == ["own", "c"]
    NestedMapping(**_spec_defaults(derived))


def test_receiver_is_left_out_whatever_it_is_called():
    class OtherReceiver(_StopBase):
        def __init__(node, x: int = 1, **kwargs: Any) -> None:
            super().__init__(**kwargs)

    derived = derive_hparam_specs(OtherReceiver)
    assert derived.not_described == ()
    assert derived.specs == {"x": HparamSpec(type="int", default=1)}


# ---------------------------------------------------------------------------
# Where the source of a call does not decide a name, the name is reported
# ---------------------------------------------------------------------------


class RequiredPair(_StopBase):
    """Two required parameters a class above may bind by position."""

    def __init__(self, a: int, b: int, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class ForwardsToRequiredPair(RequiredPair):
    """Takes nothing itself and passes ``*args`` on."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)


def test_positions_of_unknown_number_are_reported_not_guessed():
    """How many values ``*args`` holds is not in this constructor's source."""

    class PassesOnePosition(ForwardsToRequiredPair):
        def __init__(self, own: int = 0, **kwargs: Any) -> None:
            super().__init__(10, **kwargs)

    derived = derive_hparam_specs(PassesOnePosition)
    assert list(derived.specs) == ["own"]
    # ``b`` is still required: leaving it out without a word would publish a
    # node nobody can build, and --strict could not see it.
    assert derived.not_described == ("a", "b")


class SkippedMid(_StopBase):
    """The class a two-argument ``super`` jumps over."""

    def __init__(self, a: int = 1, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class BehindSkippedMid(_StopBase):
    """The class such a call reaches."""

    def __init__(self, b: int = 2, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class _SkipChain(SkippedMid, BehindSkippedMid):
    """Orders the two classes: ``SkippedMid`` first, ``BehindSkippedMid`` behind it."""


def test_two_argument_super_reaches_the_constructor_behind_its_anchor():
    class JumpsOverMid(_SkipChain):
        def __init__(self, own: int = 0, **kwargs: Any) -> None:
            super(SkippedMid, self).__init__(10, **kwargs)

    derived = derive_hparam_specs(JumpsOverMid)
    # 10 lands on ``b`` of the class behind the anchor; the constructor that
    # declares ``a`` never runs, so ``a`` is reported instead of offered.
    assert list(derived.specs) == ["own"]
    assert derived.not_described == ("a",)
    JumpsOverMid(**_spec_defaults(derived))


def test_two_argument_super_on_the_own_class_is_a_plain_super_call():
    class OwnAnchor(ThreeNames):
        def __init__(self, own: int = 0, **kwargs: Any) -> None:
            super(OwnAnchor, self).__init__(a=10, **kwargs)

    derived = derive_hparam_specs(OwnAnchor)
    assert derived.not_described == ()
    assert list(derived.specs) == ["own", "b", "c"]
    OwnAnchor(**_spec_defaults(derived))


class SharedNear(_StopBase):
    """The nearer base: ``shared`` is required here."""

    def __init__(self, shared: int, **kwargs: Any) -> None:
        self.near_shared = shared


class SharedFar(_StopBase):
    """The farther base declares the same name with a default."""

    def __init__(self, shared: int = 2, **kwargs: Any) -> None:
        self.far_shared = shared


def test_name_bound_in_a_call_on_a_farther_base_stays_free_on_the_nearer_one():
    class BindsFartherOnly(SharedNear, SharedFar):
        def __init__(self, own: int = 0, **kwargs: Any) -> None:
            SharedNear.__init__(self, **kwargs)
            SharedFar.__init__(self, shared=20)

    derived = derive_hparam_specs(BindsFartherOnly)
    assert derived.not_described == ()
    assert derived.specs == {
        "own": HparamSpec(type="int", default=0),
        "shared": HparamSpec(type="int", required=True),
    }
    node = BindsFartherOnly(shared=3)
    assert (node.near_shared, node.far_shared) == (3, 20)


def test_name_bound_in_a_call_that_also_forwards_kwargs_is_offered_nowhere():
    """A second value for it would reach that same call through ``**kwargs``."""

    class BindsAndForwards(SharedNear, SharedFar):
        def __init__(self, own: int = 0, **kwargs: Any) -> None:
            SharedFar.__init__(self, shared=20, **kwargs)

    derived = derive_hparam_specs(BindsAndForwards)
    assert "shared" not in derived.specs


def test_constructor_no_call_reaches_is_reported_not_offered():
    class CallsFartherOnly(NamedLeft, NamedRight):
        def __init__(self, own: int = 0, **kwargs: Any) -> None:
            NamedRight.__init__(self, **kwargs)

    derived = derive_hparam_specs(CallsFartherOnly)
    # NamedLeft.__init__ never runs, so nothing can set its ``a``.
    assert list(derived.specs) == ["own", "b"]
    assert derived.not_described == ("a",)
    CallsFartherOnly(**_spec_defaults(derived))


def test_base_call_inside_a_nested_class_is_not_the_constructors_own():
    """A helper class defined in the constructor makes its own ``super()`` call."""

    class RequiresWidth(_StopBase):
        def __init__(self, width: int, **kwargs: Any) -> None:
            super().__init__(**kwargs)

    class DefinesHelper(RequiresWidth):
        def __init__(self, own: int = 0, **kwargs: Any) -> None:
            class Helper(RequiresWidth):
                def __init__(self) -> None:
                    super().__init__(width=8)

            self.helper_class = Helper
            super().__init__(**kwargs)

    derived = derive_hparam_specs(DefinesHelper)
    assert derived.not_described == ()
    assert derived.specs == {
        "own": HparamSpec(type="int", default=0),
        "width": HparamSpec(type="int", required=True),
    }


class RequiresWidthFar(_StopBase):
    """Requires ``width``."""

    def __init__(self, width: int, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class FixesWidthMid(RequiresWidthFar):
    """Binds ``width`` itself."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(width=8, **kwargs)


def test_call_of_a_constructor_no_call_reaches_binds_nothing():
    class JumpsOverTheBinder(FixesWidthMid):
        def __init__(self, own: int = 0, **kwargs: Any) -> None:
            super(FixesWidthMid, self).__init__(**kwargs)

    derived = derive_hparam_specs(JumpsOverTheBinder)
    # FixesWidthMid.__init__ never runs, so nobody binds width: the caller has to.
    assert derived.not_described == ()
    assert derived.specs == {
        "own": HparamSpec(type="int", default=0),
        "width": HparamSpec(type="int", required=True),
    }
    JumpsOverTheBinder(width=4)


def test_calls_that_disagree_about_a_name_report_it():
    class BindsInOneBranch(RequiresWidthFar):
        def __init__(self, fixed: bool = False, **kwargs: Any) -> None:
            if fixed:
                super().__init__(width=8, **kwargs)
            else:
                super().__init__(**kwargs)

    derived = derive_hparam_specs(BindsInOneBranch)
    assert list(derived.specs) == ["fixed"]
    assert derived.not_described == ("width",)


def test_constructor_without_a_base_call_reports_what_lies_behind_it():
    class NeverCallsBase(WalkBase):
        def __init__(self, own: int = 0, **kwargs: Any) -> None:
            self.own = own

    derived = derive_hparam_specs(NeverCallsBase)
    assert list(derived.specs) == ["own"]
    assert derived.not_described == ("base_a", "base_b")


def test_base_call_that_keeps_the_kwargs_offers_nothing_behind_it():
    """The source decides it: nothing a caller passes arrives behind the call."""

    class KeepsKwargs(WalkBase):
        def __init__(self, own: int = 0, **kwargs: Any) -> None:
            super().__init__()
            self.extra = kwargs

    derived = derive_hparam_specs(KeepsKwargs)
    assert derived.not_described == ()
    assert list(derived.specs) == ["own"]
    KeepsKwargs(**_spec_defaults(derived))


_EXTRA_BINDINGS = {"a": 5}


def test_mapping_the_call_does_not_write_out_leaves_the_names_open():
    class SpreadsAMapping(ThreeNames):
        def __init__(self, own: int = 0, **kwargs: Any) -> None:
            super().__init__(**{**_EXTRA_BINDINGS, "b": 10}, **kwargs)

    derived = derive_hparam_specs(SpreadsAMapping)
    assert list(derived.specs) == ["own"]
    # b is bound in plain sight; whether a or c is in the mapping the source does not say.
    assert derived.not_described == ("a", "c")


def test_own_kwargs_spread_inside_a_written_out_mapping_are_passed_on():
    class SpreadsOwnKwargs(ThreeNames):
        def __init__(self, own: int = 0, **kwargs: Any) -> None:
            super().__init__(**{**kwargs, "a": 10})

    derived = derive_hparam_specs(SpreadsOwnKwargs)
    assert derived.not_described == ()
    assert list(derived.specs) == ["own", "b", "c"]
    SpreadsOwnKwargs(**_spec_defaults(derived))


def test_written_name_that_fits_two_classes_of_the_chain_is_not_guessed():
    class Twin(_StopBase):
        def __init__(self, far: int = 1, **kwargs: Any) -> None:
            super().__init__(**kwargs)

    far_twin = Twin

    class Twin(far_twin):
        def __init__(self, near: int = 2, **kwargs: Any) -> None:
            super().__init__(**kwargs)

    class CallsATwin(Twin):
        def __init__(self, own: int = 0, **kwargs: Any) -> None:
            Twin.__init__(self, near=5, **kwargs)

    derived = derive_hparam_specs(CallsATwin)
    # Both classes behind are called Twin, and the name is a local one this
    # module cannot look up: which constructor the call reaches stays open.
    assert list(derived.specs) == ["own"]
    assert derived.not_described == ("near", "far")


def test_constructor_without_readable_source_reports_what_lies_behind_it():
    namespace: dict[str, Any] = {"WalkBase": WalkBase}
    exec(
        "class Compiled(WalkBase):\n"
        "    def __init__(self, own: int = 0, **kwargs):\n"
        "        super().__init__(**kwargs)\n",
        namespace,
    )

    derived = derive_hparam_specs(namespace["Compiled"])
    assert list(derived.specs) == ["own"]
    assert derived.not_described == ("base_a", "base_b")


def test_decorator_that_hides_the_constructor_reports_what_lies_behind_it():
    def plain_wrapper(function: Any) -> Any:
        def wrapper(*args: Any, **kwargs: Any) -> None:
            return function(*args, **kwargs)

        return wrapper

    class Decorated(WalkBase):
        @plain_wrapper
        def __init__(self, own: int = 0, **kwargs: Any) -> None:
            super().__init__(**kwargs)

    derived = derive_hparam_specs(Decorated)
    # The wrapper shows neither the constructor's parameters nor its base call.
    assert derived.specs == {}
    assert derived.not_described == ("base_a", "base_b")


# ---------------------------------------------------------------------------
# Annotations and defaults at the edges of the type rules
# ---------------------------------------------------------------------------
def test_list_whose_items_may_be_none_is_json():
    """The nullable flag belongs to the whole parameter, not to an item."""

    class NullableItems(_StopBase):
        def __init__(self, values: list[int | None] = [], **kwargs: Any) -> None:
            super().__init__(**kwargs)

    derived = derive_hparam_specs(NullableItems)
    assert derived.specs == {"values": HparamSpec(type="json", default=[])}


class JsonValued(Enum):
    """An enum whose values are not scalars, but values JSON carries."""

    A = {"x": 1}
    B = {"x": 2}


class Settings(TypedDict):
    """A mapping with named keys."""

    threshold: float


def test_mapping_annotations_are_json():
    class Mappings(_StopBase):
        def __init__(
            self,
            weights: Mapping[str, float] = {"a": 0.5},
            settings: Settings = {"threshold": 0.5},
            **kwargs: Any,
        ) -> None:
            super().__init__(**kwargs)

    derived = derive_hparam_specs(Mappings)
    assert derived.specs == {
        "weights": HparamSpec(type="json", default={"a": 0.5}),
        "settings": HparamSpec(type="json", default={"threshold": 0.5}),
    }


def test_enum_without_scalar_values_is_json_when_json_carries_the_default():
    class JsonEnum(_StopBase):
        def __init__(self, value: JsonValued = JsonValued.A, **kwargs: Any) -> None:
            super().__init__(**kwargs)

    derived = derive_hparam_specs(JsonEnum)
    assert derived.specs == {"value": HparamSpec(type="json", default={"x": 1})}


def test_literal_of_enum_members_is_an_enum_of_their_values():
    class EnumLiteral(_StopBase):
        def __init__(
            self,
            color: Literal[Color.RED, Color.GREEN] = Color.RED,
            **kwargs: Any,
        ) -> None:
            super().__init__(**kwargs)

    derived = derive_hparam_specs(EnumLiteral)
    assert derived.specs == {
        "color": HparamSpec(type="enum", choices=["red", "green"], default="red")
    }


def test_literal_that_allows_none_is_nullable():
    class NullableLiteral(_StopBase):
        def __init__(self, mode: Literal["fast", None] = "fast", **kwargs: Any) -> None:
            super().__init__(**kwargs)

    derived = derive_hparam_specs(NullableLiteral)
    assert derived.specs == {
        "mode": HparamSpec(type="enum", choices=["fast"], default="fast", nullable=True)
    }


def test_default_that_contains_itself_costs_only_its_own_parameter():
    cycle: list = []
    cycle.append(cycle)

    class Cyclic(_StopBase):
        def __init__(self, value: Any = cycle, count: int = 3, **kwargs: Any) -> None:
            super().__init__(**kwargs)

    derived = derive_hparam_specs(Cyclic)
    assert derived.not_described == ("value",)
    assert derived.specs == {"count": HparamSpec(type="int", default=3)}


class UnresolvableBesideOthers(_StopBase):
    """One annotation that cannot be resolved, beside three that can."""

    def __init__(
        self,
        count: int,
        mode: Literal["a", "b"] = "a",
        ghost: GhostType | None = None,
        ratio: float | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)


def test_unresolvable_annotation_leaves_the_other_parameters_their_types():
    derived = derive_hparam_specs(UnresolvableBesideOthers)
    assert derived.not_described == ()
    assert derived.specs == {
        "count": HparamSpec(type="int", required=True),
        "mode": HparamSpec(type="enum", choices=["a", "b"], default="a"),
        "ghost": HparamSpec(type="json", default=None, nullable=True),
        "ratio": HparamSpec(type="float", default=None, nullable=True),
    }


def test_type_hints_are_resolved_once_per_constructor(monkeypatch):
    from cuvis_ai_core.utils import hparam_specs

    resolved_for = []
    real = hparam_specs.get_type_hints

    def counting(obj, *args, **kwargs):
        resolved_for.append(obj)
        return real(obj, *args, **kwargs)

    monkeypatch.setattr(hparam_specs, "get_type_hints", counting)
    derive_hparam_specs(Scalars)
    assert resolved_for == [Scalars.__init__]


def test_bare_tuple_is_json():
    class BareTuple(_StopBase):
        def __init__(self, size: tuple = (1, 2), **kwargs: Any) -> None:
            super().__init__(**kwargs)

    derived = derive_hparam_specs(BareTuple)
    assert derived.specs == {"size": HparamSpec(type="json", default=[1, 2])}


def test_mapping_default_with_keys_that_are_not_strings_is_not_described():
    """JSON has string keys only; rewriting the keys would change the default."""

    class IntKeys(_StopBase):
        def __init__(self, table: dict = {1: "a"}, **kwargs: Any) -> None:
            super().__init__(**kwargs)

    derived = derive_hparam_specs(IntKeys)
    assert derived.not_described == ("table",)
    assert derived.specs == {}


# ---------------------------------------------------------------------------
# Docstring descriptions
# ---------------------------------------------------------------------------
def test_numpy_docstring_description():
    derived = derive_hparam_specs(DocstringOnly)
    assert derived.specs["alpha"].description == "The class-level description."


def test_init_docstring_wins_over_class_docstring():
    derived = derive_hparam_specs(InitWinsDocstring)
    assert derived.specs["beta"].description == "The __init__ description wins."


def test_google_combined_name_list():
    derived = derive_hparam_specs(GoogleCombinedArgs)
    assert derived.specs["a"].description == "Shared description for both."
    assert derived.specs["b"].description == "Shared description for both."


class DescriptionOnTheNameLine(_StopBase):
    """A numpy section whose entries start their text where numpy puts the type.

    Parameters
    ----------
    channels : number of channels of the input grid (spectral bands, or the
        feature dimension of a deep feature grid).
    stride : sampling stride of the scoring grid.
    count : int
        How many items to keep.
    ratio : float, optional
    """

    def __init__(
        self,
        channels: int = 1,
        stride: int = 4,
        count: int = 3,
        ratio: float = 0.5,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)


def test_description_that_starts_on_the_name_line_is_kept_whole():
    derived = derive_hparam_specs(DescriptionOnTheNameLine)
    assert derived.specs["channels"].description == (
        "number of channels of the input grid (spectral bands, or the "
        "feature dimension of a deep feature grid)."
    )
    assert derived.specs["stride"].description == "sampling stride of the scoring grid."
    # A type stays a type: it is no description.
    assert derived.specs["count"].description == "How many items to keep."
    assert derived.specs["ratio"].description == ""


# ---------------------------------------------------------------------------
# doc_summary_for
# ---------------------------------------------------------------------------
def test_doc_summary_for_first_paragraph():
    class Documented:
        """First line of the summary.

        More detail that is not part of the summary.
        """

    assert doc_summary_for(Documented) == "First line of the summary."


def test_doc_summary_for_no_docstring():
    class Undocumented:
        pass

    assert doc_summary_for(Undocumented) == ""


# ---------------------------------------------------------------------------
# Every derived spec round-trips through the proto converter
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "node_class",
    [
        Scalars,
        Literals,
        EnumParam,
        StrOrEnum,
        Nullable,
        Lists,
        Lists2,
        JsonParams,
        Unannotated,
        Defaults,
        DefaultsReq,
        ExcludeAndSpecs,
        ExcludeAndSpecsSub,
        DocstringOnly,
        InitWinsDocstring,
    ],
)
def test_every_derived_spec_converts_to_proto(node_class):
    derived = derive_hparam_specs(node_class)
    for name, spec in derived.specs.items():
        hparam_spec_to_proto(name, spec)  # raises on anything the wire cannot carry


def test_default_keeps_the_number_it_was_written_as_on_the_wire():
    """The JSON text carries the default as written, whatever the parameter's type is."""

    class NumbersOnFloat(_StopBase):
        def __init__(self, ratio: float = 1, exact: float = 1.0, **kwargs: Any) -> None:
            super().__init__(**kwargs)

    derived = derive_hparam_specs(NumbersOnFloat)
    assert hparam_spec_to_proto("ratio", derived.specs["ratio"]).default_json == "1"
    assert hparam_spec_to_proto("exact", derived.specs["exact"]).default_json == "1.0"


# ---------------------------------------------------------------------------
# No torch / Node import at module import time
# ---------------------------------------------------------------------------
def test_module_imports_without_torch_or_node():
    script = (
        "import sys\n"
        "import cuvis_ai_core.utils.hparam_specs\n"
        "assert 'torch' not in sys.modules, 'torch was imported'\n"
        "assert 'cuvis_ai_core.node.node' not in sys.modules, 'Node was imported'\n"
        "print('OK')\n"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", script],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[2],
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK" in result.stdout


def test_derived_hparams_is_frozen_dataclass():
    derived = derive_hparam_specs(Scalars)
    assert isinstance(derived, DerivedHparams)
    with pytest.raises(Exception):
        derived.specs = {}  # type: ignore[misc]
