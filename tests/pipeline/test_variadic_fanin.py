"""A variadic (fan-in) input port collects a value from every inbound
connection into a list at runtime; non-variadic ports take a single value."""

from __future__ import annotations

import pytest
import torch
import yaml

from cuvis_ai_core.node import Node
from cuvis_ai_core.pipeline.export import PipelineSpanModule, select_span
from cuvis_ai_core.pipeline.pipeline import CuvisPipeline
from cuvis_ai_core.utils.node_registry import NodeRegistry
from cuvis_ai_schemas.enums import ExecutionStage
from cuvis_ai_schemas.pipeline import PortSpec

_CAPTURED: dict = {}


class _Source(Node):
    INPUT_SPECS: dict[str, PortSpec] = {}
    OUTPUT_SPECS = {"out": PortSpec(dtype=torch.float32, shape=(-1,))}

    def __init__(self, value: float = 0.0, **kwargs) -> None:
        super().__init__(**kwargs)
        self._value = value

    def forward(self, **_):
        return {"out": torch.tensor([self._value])}

    def load(self, params, serial_dir) -> None:
        return None


class _FanInSink(Node):
    INPUT_SPECS = {
        "items": PortSpec(dtype=torch.float32, shape=(-1,), variadic=True),
    }
    OUTPUT_SPECS = {"merged": PortSpec(dtype=torch.float32, shape=(-1,))}

    def forward(self, items, **_):
        _CAPTURED["items"] = items
        return {"merged": torch.cat(items)}

    def load(self, params, serial_dir) -> None:
        return None


def test_variadic_port_collects_list_from_multiple_sources() -> None:
    _CAPTURED.clear()
    pipeline = CuvisPipeline("fan_in")
    a = _Source(1.0, name="a")
    b = _Source(2.0, name="b")
    sink = _FanInSink(name="sink")

    pipeline.connect(a.outputs.out, sink.inputs.items)
    pipeline.connect(b.outputs.out, sink.inputs.items)

    outputs = pipeline.forward(batch={}, stage=ExecutionStage.INFERENCE)

    # The variadic port delivered one value per inbound connection, as a list.
    assert isinstance(_CAPTURED["items"], list)
    assert len(_CAPTURED["items"]) == 2
    merged = torch.sort(outputs[(sink.name, "merged")]).values
    torch.testing.assert_close(merged, torch.tensor([1.0, 2.0]))


class _TwoOutputs(Node):
    """Gives ``value`` on ``out`` and ``value + 100`` on ``more``."""

    INPUT_SPECS = {"start": PortSpec(dtype=torch.float32, shape=(-1,))}
    OUTPUT_SPECS = {
        "out": PortSpec(dtype=torch.float32, shape=(-1,)),
        "more": PortSpec(dtype=torch.float32, shape=(-1,)),
    }

    def __init__(self, value: float = 0.0, **kwargs) -> None:
        super().__init__(value=value, **kwargs)
        self.value = value

    def forward(self, start, **_):
        return {"out": start + self.value, "more": start + self.value + 100.0}


# The connections into the sink, in the order they are made. Nodes are created as a, b, c.
ORDERS = {
    "against the node order": ["c.out", "a.out", "b.out"],
    "one node twice in a row": ["b.more", "b.out", "a.out"],
    "one node twice, another between": ["a.out", "b.out", "a.more"],
    "one port twice, another between": ["a.out", "b.out", "a.out"],
    "a node with two, then others": ["a.out", "a.more", "b.out", "c.out"],
}


@pytest.fixture
def fan_in(request, monkeypatch) -> tuple[CuvisPipeline, list[float]]:
    """A pipeline with the connections of one case, and the values the sink has to get."""
    registry = dict(NodeRegistry._builtin_registry)
    monkeypatch.setattr(NodeRegistry, "_builtin_registry", registry)
    for node_class in (_TwoOutputs, _FanInSink):
        NodeRegistry.register(node_class)
    pipeline = CuvisPipeline("fan_in")
    nodes = {
        name: _TwoOutputs(value, name=name)
        for name, value in (("a", 1.0), ("b", 2.0), ("c", 3.0))
    }
    for node in nodes.values():
        pipeline._assign_counter_and_add_node(node)
    sink = _FanInSink(name="sink")
    expected = []
    for connection in ORDERS[request.param]:
        name, port = connection.split(".")
        pipeline.connect(getattr(nodes[name].outputs, port), sink.inputs.items)
        expected.append(nodes[name].value + (100.0 if port == "more" else 0.0))
    return pipeline, expected


def _merged(pipeline: CuvisPipeline) -> list[float]:
    outputs = pipeline.forward(
        batch={"start": torch.zeros(1)}, stage=ExecutionStage.INFERENCE
    )
    return outputs[("sink", "merged")].tolist()


@pytest.mark.parametrize("fan_in", ORDERS, indirect=True)
def test_a_variadic_port_gets_its_values_in_the_order_of_the_connections(
    fan_in, tmp_path
) -> None:
    pipeline, expected = fan_in
    assert _merged(pipeline) == expected

    for cycle in range(2):
        path = tmp_path / f"cycle_{cycle}.yaml"
        pipeline.save_to_file(path)
        pipeline = CuvisPipeline.load_pipeline(path)
        assert _merged(pipeline) == expected, f"after save and load number {cycle + 1}"


@pytest.mark.parametrize("fan_in", ORDERS, indirect=True)
def test_saving_a_loaded_pipeline_keeps_its_connections(fan_in, tmp_path) -> None:
    pipeline, _ = fan_in
    first, second = tmp_path / "first.yaml", tmp_path / "second.yaml"

    pipeline.save_to_file(first)
    CuvisPipeline.load_pipeline(first).save_to_file(second)

    saved = [
        yaml.safe_load(path.read_text())["connections"] for path in (first, second)
    ]
    assert saved[0] == saved[1]


@pytest.mark.parametrize("fan_in", ORDERS, indirect=True)
def test_an_exported_span_reads_the_values_in_the_order_of_the_connections(
    fan_in,
) -> None:
    pipeline, expected = fan_in
    used = sorted({name for name in ("a", "b", "c") if name in _sources(pipeline)})

    span = PipelineSpanModule(
        select_span(pipeline, [f"{name}.start" for name in used], ["sink.merged"])
    )

    (merged,) = span(*[torch.zeros(1) for _ in used])
    assert merged.tolist() == expected


@pytest.mark.parametrize("fan_in", ["one node twice, another between"], indirect=True)
def test_a_port_for_one_value_takes_the_last_connection(fan_in, tmp_path) -> None:
    pipeline, _ = fan_in
    nodes = {node.name: node for node in pipeline.nodes}
    for connection in ("a.out", "b.out", "a.more"):
        name, port = connection.split(".")
        pipeline.connect(getattr(nodes[name].outputs, port), nodes["c"].inputs.start)

    pipeline.save_to_file(tmp_path / "saved.yaml")
    loaded = CuvisPipeline.load_pipeline(tmp_path / "saved.yaml")

    for one in (pipeline, loaded):
        outputs = one.forward(
            batch={"start": torch.zeros(1)}, stage=ExecutionStage.INFERENCE
        )
        assert outputs[("c", "out")].tolist() == [101.0 + 3.0]


@pytest.mark.parametrize("fan_in", ["a node with two, then others"], indirect=True)
def test_a_connection_made_after_a_node_was_removed_comes_last(fan_in) -> None:
    pipeline, _ = fan_in
    nodes = {node.name: node for node in pipeline.nodes}
    pipeline._graph.remove_node(nodes["a"])  # leaves b and c
    late = _TwoOutputs(4.0, name="late")

    pipeline.connect(late.outputs.out, nodes["sink"].inputs.items)

    assert _merged(pipeline) == [2.0, 3.0, 4.0]


def _sources(pipeline: CuvisPipeline) -> set[str]:
    return {
        connection.source.split(".")[0]
        for connection in pipeline.serialize().connections
    }


def test_variadic_flag_rejected_on_output_spec() -> None:
    """variadic is input-only; setting it on an OUTPUT_SPECS entry is an error."""

    class _BadOutput(Node):
        OUTPUT_SPECS = {
            "out": PortSpec(dtype=torch.float32, shape=(-1,), variadic=True),
        }

        def forward(self, **_):
            return {"out": torch.zeros(1)}

    try:
        _BadOutput(name="bad")
    except TypeError as exc:
        assert "variadic" in str(exc)
    else:
        raise AssertionError("expected TypeError for variadic output spec")
