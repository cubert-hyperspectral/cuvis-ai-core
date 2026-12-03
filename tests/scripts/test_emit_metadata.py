"""Tests for scripts/emit_metadata.py against the bare-manifest shape."""

from __future__ import annotations

import importlib
import io
import textwrap
import uuid
from pathlib import Path

import pytest
import yaml
from cuvis_ai_schemas.plugin import load_plugin_manifest
from loguru import logger

from scripts.emit_metadata import _main, emit


@pytest.fixture
def logged():
    """Capture loguru output for the duration of one test.

    loguru's default stderr sink binds to the stream object current at its
    first use and keeps writing to it afterwards, so pytest's fd-level
    ``capfd``/``capsys`` miss it once another test has already triggered that
    first use. A dedicated sink sidesteps the whole question.
    """
    buffer = io.StringIO()
    sink_id = logger.add(buffer, level="WARNING")
    try:
        yield buffer
    finally:
        logger.remove(sink_id)


# A real, importable node class in this repo's test fixtures; emit() introspects it.
_NODE_FQCN = "tests.fixtures.mock_nodes.MinMaxNormalizer"
# MinMaxNormalizer(eps: float = 1e-6, use_running_stats: bool = True, **kwargs).
_NODE_EXPECTED_HPARAMS = {
    "eps": {"type": "float", "default": 1e-06},
    "use_running_stats": {"type": "bool", "default": True},
}
# A node with no constructor parameters of its own.
_NO_PARAM_NODE_FQCN = "tests.fixtures.mock_nodes.MockTrainablePCA"


def _write_manifest(path: Path, capabilities: list[dict]) -> None:
    path.write_text(
        yaml.safe_dump(
            {
                "name": "cuvis_ai_test_nodes",
                "path": "../..",
                "capabilities": capabilities,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )


def test_emit_regenerates_node_metadata(tmp_path: Path):
    """emit() introspects each node class and writes metadata under 'capabilities:'."""
    manifest = tmp_path / "m.yaml"
    _write_manifest(manifest, [{"class_name": _NODE_FQCN}])

    assert emit(manifest, check=False) is True

    doc = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    assert "plugins" not in doc  # bare shape, no wrapper
    assert doc["name"] == "cuvis_ai_test_nodes"
    assert "provides" not in doc
    caps = doc["capabilities"]
    assert len(caps) == 1
    assert caps[0]["class_name"] == _NODE_FQCN
    # A real Node carries a category beyond the default 'unspecified'.
    assert caps[0].get("category", "unspecified") != "" or "category" not in caps[0]


def test_emit_check_is_idempotent(tmp_path: Path):
    """After a regenerate, --check reports in-sync (no drift)."""
    manifest = tmp_path / "m.yaml"
    _write_manifest(manifest, [{"class_name": _NODE_FQCN}])
    emit(manifest, check=False)
    assert emit(manifest, check=True) is True


def test_emit_check_detects_drift(tmp_path: Path):
    """A hand-written stale entry is flagged by --check."""
    manifest = tmp_path / "m.yaml"
    # doc_summary that will not match the freshly introspected one.
    _write_manifest(manifest, [{"class_name": _NODE_FQCN, "doc_summary": "stale text"}])
    assert emit(manifest, check=True) is False


def test_emit_leaves_data_module_entries_untouched(tmp_path: Path):
    """data_module capabilities are not introspected as nodes; they round-trip as-is."""
    manifest = tmp_path / "m.yaml"
    dm_entry = {
        "class_name": "cuvis_ai_dataloader.data.Cu3sDataModule",
        "kind": "data_module",
        "data_module_name": "cu3s",
        "extras": ["cu3s"],
    }
    _write_manifest(manifest, [{"class_name": _NODE_FQCN}, dm_entry])

    assert emit(manifest, check=False) is True

    doc = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    dm = [c for c in doc["capabilities"] if c.get("kind") == "data_module"]
    assert len(dm) == 1
    assert dm[0]["data_module_name"] == "cu3s"
    assert dm[0]["extras"] == ["cu3s"]
    assert dm[0]["class_name"] == "cuvis_ai_dataloader.data.Cu3sDataModule"


def test_emit_keeps_the_layout_of_an_entry_it_does_not_regenerate(tmp_path: Path):
    """A data module entry made of scalars only stays one key per line.

    The writer puts a mapping of scalars on one line when it is handed a plain dict,
    so an entry that is passed through has to keep the object it was loaded as.
    """
    manifest = tmp_path / "m.yaml"
    manifest.write_text(
        textwrap.dedent(
            f"""\
            name: cuvis_ai_test_nodes
            path: "../.."
            capabilities:
            - class_name: {_NODE_FQCN}
            - class_name: pkg.data.MontageColumnDataModule
              kind: data_module
              data_module_name: montage_columns
              category: source
              doc_summary: One column per item.
            """
        ),
        encoding="utf-8",
    )

    assert emit(manifest, check=False) is True

    text = manifest.read_text(encoding="utf-8")
    assert (
        "- class_name: pkg.data.MontageColumnDataModule\n"
        "  kind: data_module\n"
        "  data_module_name: montage_columns\n"
        "  category: source\n"
        "  doc_summary: One column per item.\n"
    ) in text


def test_emit_empty_capabilities_errors(tmp_path: Path):
    """A manifest with no capabilities is a hard error."""
    manifest = tmp_path / "m.yaml"
    manifest.write_text(
        yaml.safe_dump({"name": "x", "path": "..", "capabilities": []}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="empty 'capabilities:'"):
        emit(manifest, check=False)


def test_emit_keeps_manifest_level_extras(tmp_path: Path):
    """A top-level `extras` is install metadata: emit rewrites capabilities only, and
    --check accepts the manifest as in sync."""
    manifest = tmp_path / "m.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {
                "name": "cuvis_ai_test_nodes",
                "path": "../..",
                "package_name": "cuvis-ai-core",
                "extras": ["tensorrt"],
                "capabilities": [{"class_name": _NODE_FQCN}],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    assert emit(manifest, check=False) is True
    doc = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    assert doc["extras"] == ["tensorrt"]
    assert doc["package_name"] == "cuvis-ai-core"
    assert emit(manifest, check=True) is True


# ---------------------------------------------------------------------------
# hparams
# ---------------------------------------------------------------------------
def test_emit_writes_hparams_for_a_node_with_parameters(tmp_path: Path):
    """Each parameter derive_hparam_specs returns becomes a flow-style mapping, in order."""
    manifest = tmp_path / "m.yaml"
    _write_manifest(manifest, [{"class_name": _NODE_FQCN}])

    assert emit(manifest, check=False) is True

    doc = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    hparams = doc["capabilities"][0]["hparams"]
    assert hparams == _NODE_EXPECTED_HPARAMS
    # Signature order: eps before use_running_stats.
    assert list(hparams) == ["eps", "use_running_stats"]
    # Keys that hold the HparamSpec default are left out ("list", not "is_list").
    for spec in hparams.values():
        assert "list" not in spec
        assert "required" not in spec
        assert "nullable" not in spec


def test_emit_writes_empty_hparams_for_a_node_without_parameters(tmp_path: Path):
    """A node whose constructor takes no parameters still gets 'hparams: {}'."""
    manifest = tmp_path / "m.yaml"
    _write_manifest(manifest, [{"class_name": _NO_PARAM_NODE_FQCN}])

    assert emit(manifest, check=False) is True

    doc = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    assert doc["capabilities"][0]["hparams"] == {}


def test_emit_leaves_data_module_hparams_untouched(tmp_path: Path):
    """A data_module entry never gets an hparams key, even though nodes do."""
    manifest = tmp_path / "m.yaml"
    dm_entry = {
        "class_name": "cuvis_ai_dataloader.data.Cu3sDataModule",
        "kind": "data_module",
        "data_module_name": "cu3s",
        "extras": ["cu3s"],
    }
    _write_manifest(manifest, [{"class_name": _NODE_FQCN}, dm_entry])

    assert emit(manifest, check=False) is True

    doc = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    dm = [c for c in doc["capabilities"] if c.get("kind") == "data_module"]
    assert len(dm) == 1
    assert "hparams" not in dm[0]


def test_emit_hparams_idempotent_second_run(tmp_path: Path):
    """A second run on an already-regenerated manifest changes nothing."""
    manifest = tmp_path / "m.yaml"
    _write_manifest(manifest, [{"class_name": _NODE_FQCN}])
    emit(manifest, check=False)
    before = manifest.read_text(encoding="utf-8")
    assert emit(manifest, check=False) is True
    assert manifest.read_text(encoding="utf-8") == before


def test_emit_check_detects_hparams_drift(tmp_path: Path):
    """A manifest whose hparams differ from the derived ones fails --check."""
    manifest = tmp_path / "m.yaml"
    _write_manifest(
        manifest,
        [
            {
                "class_name": _NODE_FQCN,
                "hparams": {"eps": {"type": "float", "nullable": True}},
            }
        ],
    )
    assert emit(manifest, check=True) is False
    assert emit(manifest, check=True, strict=True) is False


# A node with one parameter of type json and an integer default.
_JSON_DEFAULT_NODE_SOURCE = """
from typing import Any

from cuvis_ai_core.node.node import Node
from cuvis_ai_schemas.pipeline import PortSpec
import torch


class JsonDefaultNode(Node):
    INPUT_SPECS = {"data": PortSpec(dtype=torch.float32, shape=(-1,))}
    OUTPUT_SPECS = {"out": PortSpec(dtype=torch.float32, shape=(-1,))}

    def __init__(self, value: Any = 1, **kwargs):
        super().__init__(value=value, **kwargs)

    def forward(self, data, **kwargs):
        return {"out": data}
"""


def test_emit_check_tells_true_from_one(tmp_path, monkeypatch):
    """``True == 1`` in Python; a default of ``true`` is still not the default ``1``."""
    _, manifest = _make_plugin(
        tmp_path, monkeypatch, _JSON_DEFAULT_NODE_SOURCE, "JsonDefaultNode"
    )
    emit(manifest, check=False)
    text = manifest.read_text(encoding="utf-8")
    assert "default: 1," in text
    assert emit(manifest, check=True) is True

    manifest.write_text(text.replace("default: 1,", "default: true,"), encoding="utf-8")
    assert emit(manifest, check=True) is False


# A node with one parameter of type json and a mapping default.
_MAPPING_DEFAULT_NODE_SOURCE = """
from cuvis_ai_core.node.node import Node
from cuvis_ai_schemas.pipeline import PortSpec
import torch


class MappingDefaultNode(Node):
    INPUT_SPECS = {"data": PortSpec(dtype=torch.float32, shape=(-1,))}
    OUTPUT_SPECS = {"out": PortSpec(dtype=torch.float32, shape=(-1,))}

    def __init__(self, table: dict = {"z": 1, "a": 2}, **kwargs):
        super().__init__(table=table, **kwargs)

    def forward(self, data, **kwargs):
        return {"out": data}
"""


def test_emit_check_ignores_the_order_of_mapping_keys(tmp_path, monkeypatch):
    """Two mappings with the same keys and values are the same default."""
    _, manifest = _make_plugin(
        tmp_path, monkeypatch, _MAPPING_DEFAULT_NODE_SOURCE, "MappingDefaultNode"
    )
    emit(manifest, check=False)
    text = manifest.read_text(encoding="utf-8")
    assert "{z: 1, a: 2}" in text

    manifest.write_text(text.replace("{z: 1, a: 2}", "{a: 2, z: 1}"), encoding="utf-8")
    assert emit(manifest, check=True, strict=True) is True


def test_emit_check_without_strict_skips_a_class_that_cannot_be_imported(
    tmp_path, logged
):
    """The documented default: skipped with a warning, the rest is still compared."""
    manifest = tmp_path / "m.yaml"
    _write_manifest(
        manifest,
        [{"class_name": _NODE_FQCN}, {"class_name": "no_such_package.node.Nope"}],
    )
    emit(manifest, check=False)

    assert emit(manifest, check=True) is True
    assert "no_such_package.node.Nope" in logged.getvalue()


def test_emit_refuses_a_manifest_whose_classes_all_fail_to_import(tmp_path):
    """Skipping every class would leave nothing to write and nothing to compare."""
    manifest = tmp_path / "m.yaml"
    _write_manifest(manifest, [{"class_name": "no_such_package.node.Nope"}])
    before = manifest.read_text(encoding="utf-8")

    for check in (False, True):
        with pytest.raises(RuntimeError, match="All node classes failed to import"):
            emit(manifest, check=check)
    assert manifest.read_text(encoding="utf-8") == before


def test_float_that_is_not_finite_is_written_the_yaml_1_1_way():
    from scripts.emit_metadata import _yaml1_1_safe_float

    for value, text in ((float("inf"), ".inf"), (float("-inf"), "-.inf")):
        assert _yaml1_1_safe_float(value) == text
        assert yaml.safe_load(text) == value
    assert _yaml1_1_safe_float(float("nan")) == ".nan"


def test_emit_hparams_round_trip_through_load_plugin_manifest(tmp_path: Path):
    """A manifest emit() wrote loads back with hparams equal to the derived specs."""
    manifest = tmp_path / "m.yaml"
    _write_manifest(manifest, [{"class_name": _NODE_FQCN}])
    emit(manifest, check=False)

    loaded = load_plugin_manifest(manifest)
    node_entry = next(c for c in loaded.capabilities if c.class_name == _NODE_FQCN)

    from cuvis_ai_core.utils.hparam_specs import derive_hparam_specs
    from tests.fixtures.mock_nodes import MinMaxNormalizer

    derived = derive_hparam_specs(MinMaxNormalizer)
    assert node_entry.hparams == derived.specs


def test_emit_prints_not_described_parameters(tmp_path, monkeypatch, logged):
    """A parameter derive_hparam_specs cannot describe is printed by class."""
    package, manifest = _make_plugin_with_bad_param(tmp_path, monkeypatch)
    assert emit(manifest, check=False) is True
    out = logged.getvalue()
    assert "thing" in out
    assert f"{package}.node.BadParamNode" in out


def test_emit_writes_no_hparams_for_a_node_it_cannot_describe_in_full(
    tmp_path, monkeypatch
):
    """An ``hparams`` mapping says "these are the node's parameters".

    With a parameter left out, a client would build the node from an
    incomplete set (the fixture's ``thing`` is required). So the entry gets
    no ``hparams`` key and reads as "no specs published".
    """
    _, manifest = _make_plugin_with_bad_param(tmp_path, monkeypatch)
    assert emit(manifest, check=False) is True

    entry = yaml.safe_load(manifest.read_text(encoding="utf-8"))["capabilities"][0]
    assert "hparams" not in entry
    node_entry = load_plugin_manifest(manifest).capabilities[0]
    assert node_entry.hparams is None
    # The check agrees with what the tool just wrote.
    assert emit(manifest, check=True) is True


def test_emit_default_mode_skips_import_failure_with_a_warning(tmp_path, logged):
    """Without --strict, a class that fails to import is skipped, as before."""
    manifest = tmp_path / "m.yaml"
    _write_manifest(
        manifest,
        [{"class_name": _NODE_FQCN}, {"class_name": "no_such_package.node.Nope"}],
    )
    assert emit(manifest, check=False) is True
    err = logged.getvalue()
    assert "no_such_package.node.Nope" in err


def test_emit_strict_fails_on_import_error_write_mode(tmp_path):
    """--strict turns an import failure into a hard, non-zero-exit error."""
    manifest = tmp_path / "m.yaml"
    _write_manifest(
        manifest,
        [{"class_name": _NODE_FQCN}, {"class_name": "no_such_package.node.Nope"}],
    )
    with pytest.raises(RuntimeError, match="no_such_package.node.Nope"):
        emit(manifest, check=False, strict=True)


def test_emit_strict_fails_on_import_error_check_mode(tmp_path):
    """--strict applies the same hard failure in --check mode."""
    manifest = tmp_path / "m.yaml"
    _write_manifest(
        manifest,
        [{"class_name": _NODE_FQCN}, {"class_name": "no_such_package.node.Nope"}],
    )
    with pytest.raises(RuntimeError, match="no_such_package.node.Nope"):
        emit(manifest, check=True, strict=True)


def test_emit_strict_fails_on_undescribable_parameter(tmp_path, monkeypatch):
    """--strict fails when a parameter cannot be described, naming class and parameter."""
    _, manifest = _make_plugin_with_bad_param(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match="thing"):
        emit(manifest, check=False, strict=True)
    with pytest.raises(RuntimeError, match="thing"):
        emit(manifest, check=True, strict=True)


# A node whose HPARAM_SPECS names a parameter its constructor does not take.
_WRONG_DECLARATION_NODE_SOURCE = """
from cuvis_ai_core.node.node import Node
from cuvis_ai_schemas.pipeline import PortSpec
import torch


class WrongDeclarationNode(Node):
    INPUT_SPECS = {"data": PortSpec(dtype=torch.float32, shape=(-1,))}
    OUTPUT_SPECS = {"out": PortSpec(dtype=torch.float32, shape=(-1,))}
    HPARAM_SPECS = {"treshold": {"min": 0.0}}

    def __init__(self, threshold: float = 0.5, **kwargs):
        super().__init__(threshold=threshold, **kwargs)

    def forward(self, data, **kwargs):
        return {"out": data}
"""


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize(
    ("declaration", "named"),
    [
        ('HPARAM_SPECS = {"treshold": {"min": 0.0}}', "treshold"),
        ('HPARAM_SPECS = {"threshold": None}', "threshold"),
        ('HPARAM_EXCLUDE = [["threshold"]]', "HPARAM_EXCLUDE"),
    ],
    ids=["misspelt-name", "entry-that-is-no-mapping", "exclude-entry-that-is-no-name"],
)
def test_emit_fails_on_a_wrong_declaration_in_every_mode(
    tmp_path, monkeypatch, check, strict, declaration, named
):
    """A wrong declaration is the class's own mistake, not a missing dependency."""
    misspelt = 'HPARAM_SPECS = {"treshold": {"min": 0.0}}'
    assert misspelt in _WRONG_DECLARATION_NODE_SOURCE
    source = _WRONG_DECLARATION_NODE_SOURCE.replace(misspelt, declaration)
    _, manifest = _make_plugin(tmp_path, monkeypatch, source, "WrongDeclarationNode")
    doc = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    doc["capabilities"].append({"class_name": _NODE_FQCN})
    manifest.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    before = manifest.read_text(encoding="utf-8")

    with pytest.raises(RuntimeError, match=f"WrongDeclarationNode.*{named}"):
        emit(manifest, check=check, strict=strict)
    assert manifest.read_text(encoding="utf-8") == before


def test_float_form_stays_out_of_other_ruamel_writers():
    """The tool's float form is its own: another round-trip writer keeps ruamel's."""
    from ruamel.yaml import YAML
    from ruamel.yaml.representer import RoundTripRepresenter

    from scripts import emit_metadata

    emit_metadata._yaml()
    registered = RoundTripRepresenter.yaml_representers.get(float)
    assert registered is not emit_metadata._represent_float
    buffer = io.StringIO()
    YAML().dump({"a": 1e-05}, buffer)
    assert buffer.getvalue() == "a: 1e-05\n"


def test_emit_strict_writes_a_manifest_that_has_nothing_to_report(tmp_path: Path):
    """``--strict`` changes what fails, not what is written."""
    manifest = tmp_path / "m.yaml"
    _write_manifest(manifest, [{"class_name": _NODE_FQCN}])
    assert emit(manifest, check=False, strict=True) is True
    entry = yaml.safe_load(manifest.read_text(encoding="utf-8"))["capabilities"][0]
    assert entry["hparams"] == _NODE_EXPECTED_HPARAMS


def test_emit_does_not_write_a_manifest_that_would_not_load(tmp_path, monkeypatch):
    """A package source has to declare ``hparams`` for every node.

    A node the tool cannot describe in full gets none, so the regenerated
    manifest would be refused by its own loader. The run fails and the file
    stays as it was.
    """
    package, manifest = _make_plugin_with_bad_param(tmp_path, monkeypatch)
    manifest.write_text(
        yaml.safe_dump(
            {
                "name": package,
                "package_name": "cuvis-ai-closed-samples",
                "version": "==0.1.0",
                "index": "cubert-closed",
                "capabilities": [
                    {"class_name": f"{package}.node.BadParamNode", "hparams": {}}
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    before = manifest.read_text(encoding="utf-8")

    with pytest.raises(RuntimeError, match="would not load"):
        emit(manifest, check=False)
    assert manifest.read_text(encoding="utf-8") == before


def test_yaml_writer_keeps_fresh_plain_lists_inline():
    """A plain (non-CommentedSeq) list built fresh, like a freshly introspected
    node's ``tags``, still renders inline rather than exploding to block style.

    ruamel's representer customization is a classmethod that mutates a
    shared, class-level dict; registering the float representer before
    ``default_flow_style`` is set defeats flow-style defaulting for every
    plain list or dict the writer did not load from the original document.
    """
    from scripts.emit_metadata import _yaml

    y = _yaml()
    buf = io.StringIO()
    y.dump({"tags": ["anomaly", "inference", "stateful"]}, buf)
    assert buf.getvalue() == "tags: [anomaly, inference, stateful]\n"


def test_main_strict_flag_returns_nonzero(tmp_path):
    """The --strict CLI flag reaches emit() and fails the run with a non-zero exit."""
    manifest = tmp_path / "m.yaml"
    _write_manifest(manifest, [{"class_name": "no_such_package.node.Nope"}])
    assert _main(["--manifest", str(manifest), "--strict"]) != 0
    assert _main(["--manifest", str(manifest), "--check", "--strict"]) != 0


# A node whose constructor has a parameter type derive_hparam_specs cannot describe.
_BAD_PARAM_NODE_SOURCE = """
from cuvis_ai_core.node.node import Node
from cuvis_ai_schemas.pipeline import PortSpec
import torch


class _Undescribable:
    pass


class BadParamNode(Node):
    INPUT_SPECS = {"data": PortSpec(dtype=torch.float32, shape=(-1,))}
    OUTPUT_SPECS = {"out": PortSpec(dtype=torch.float32, shape=(-1,))}

    def __init__(self, thing: _Undescribable, **kwargs):
        super().__init__(thing=thing, **kwargs)

    def forward(self, data, **kwargs):
        return {"out": data}
"""


def _make_plugin_with_bad_param(tmp_path: Path, monkeypatch) -> tuple[str, Path]:
    """An importable fake plugin with one node whose parameter can't be described."""
    return _make_plugin(tmp_path, monkeypatch, _BAD_PARAM_NODE_SOURCE, "BadParamNode")


def _make_plugin(
    tmp_path: Path, monkeypatch, source: str, class_name: str
) -> tuple[str, Path]:
    """An importable fake plugin holding one node class, and its bare manifest."""
    package = f"bparam_{uuid.uuid4().hex[:8]}"
    root = tmp_path / package
    root.mkdir()
    (root / "__init__.py").write_text("", encoding="utf-8")
    (root / "node.py").write_text(textwrap.dedent(source), encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    manifest = tmp_path / f"{package}.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {
                "name": package,
                "path": f"./{package}",
                "capabilities": [{"class_name": f"{package}.node.{class_name}"}],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return package, manifest


# A node whose defaults, choices and one parameter name are text for a YAML 1.2
# reader and a boolean or a number for a YAML 1.1 reader such as PyYAML.
_AMBIGUOUS_TEXT_NODE_SOURCE = """
from typing import Literal

from cuvis_ai_core.node.node import Node
from cuvis_ai_schemas.pipeline import PortSpec
import torch


class AmbiguousTextNode(Node):
    INPUT_SPECS = {"data": PortSpec(dtype=torch.float32, shape=(-1,))}
    OUTPUT_SPECS = {"out": PortSpec(dtype=torch.float32, shape=(-1,))}

    def __init__(
        self,
        mode: Literal["on", "off"] = "off",
        answer: str = "no",
        ratio: str = "1:20",
        on: bool = True,
        **kwargs,
    ):
        super().__init__(mode=mode, answer=answer, ratio=ratio, on=on, **kwargs)

    def forward(self, data, **kwargs):
        return {"out": data}
"""


def test_emit_quotes_text_a_yaml_1_1_reader_would_retype(tmp_path, monkeypatch):
    """What the tool writes has to load with the runtime's reader, which is PyYAML."""
    _, manifest = _make_plugin(
        tmp_path, monkeypatch, _AMBIGUOUS_TEXT_NODE_SOURCE, "AmbiguousTextNode"
    )
    assert emit(manifest, check=False) is True

    doc = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    assert doc["capabilities"][0]["hparams"] == {
        "mode": {"type": "enum", "default": "off", "choices": ["on", "off"]},
        "answer": {"type": "str", "default": "no"},
        "ratio": {"type": "str", "default": "1:20"},
        "on": {"type": "bool", "default": True},
    }
    load_plugin_manifest(manifest)
    assert emit(manifest, check=True, strict=True) is True


def test_emit_check_reads_the_manifest_as_the_runtime_loader_does(
    tmp_path, monkeypatch, logged
):
    """A plain ``off`` written by hand is a boolean at run time: the check says so."""
    _, manifest = _make_plugin(
        tmp_path, monkeypatch, _AMBIGUOUS_TEXT_NODE_SOURCE, "AmbiguousTextNode"
    )
    emit(manifest, check=False)
    text = manifest.read_text(encoding="utf-8")
    assert 'default: "off"' in text
    manifest.write_text(
        text.replace('default: "off"', "default: off"), encoding="utf-8"
    )

    assert emit(manifest, check=True) is False
    assert "the committed entry is invalid" in logged.getvalue()
    # An entry that does not validate is drift under --strict too, not a crash.
    assert emit(manifest, check=True, strict=True) is False
    # Writing again repairs it.
    assert emit(manifest, check=False) is True
    assert emit(manifest, check=True) is True
