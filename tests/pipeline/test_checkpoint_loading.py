"""Checkpoint loading accepts tensors and plain containers only, and says why it refuses."""

import io
import pickle
from dataclasses import dataclass

import pytest
import torch

from cuvis_ai_core.pipeline.pipeline import CuvisPipeline


@dataclass
class _Canary:
    """A harmless class a checkpoint may not carry; the loader must refuse it."""

    label: str = "canary"


def _fitted_pipeline(node_cls):
    pipeline = CuvisPipeline("checkpoint_loading")
    node = node_cls(input_dim=3, hidden_dim=2)
    pipeline._graph.add_node(node)
    node.statistical_initialization(iter([{"data": torch.randn(1, 4, 4, 3)}]))
    return pipeline, node


def _save(pipeline, tmp_path):
    config_path = tmp_path / "pipeline.yaml"
    pipeline.save_to_file(config_path)
    return config_path, config_path.with_suffix(".pt")


@pytest.fixture
def load_kwargs(monkeypatch):
    """Record the keyword arguments of every torch.load call."""
    seen: list[dict] = []
    real_load = torch.load

    def spy(*args, **kwargs):
        seen.append(kwargs)
        return real_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", spy)
    return seen


def test_restore_loads_with_weights_only(
    mock_statistical_trainable_node, tmp_path, load_kwargs
):
    pipeline, _ = _fitted_pipeline(mock_statistical_trainable_node)
    _, weights = _save(pipeline, tmp_path)

    pipeline._restore_weights_from_checkpoint(weights)

    assert [kwargs.get("weights_only") for kwargs in load_kwargs] == [True]


def test_restore_refuses_a_non_tensor_object(mock_statistical_trainable_node, tmp_path):
    pipeline, node = _fitted_pipeline(mock_statistical_trainable_node)
    before = node.fitted_mean.clone()
    weights = tmp_path / "canary.pt"
    torch.save({"state_dict": {node.name: {"fitted_mean": _Canary()}}}, weights)

    with pytest.raises(pickle.UnpicklingError, match="_Canary"):
        pipeline._restore_weights_from_checkpoint(weights)

    assert torch.equal(node.fitted_mean, before)


@pytest.mark.parametrize(
    ("payload", "found"),
    [
        (torch.zeros(2), "Tensor"),
        ([torch.zeros(2)], "list"),
        ({"state_dict": [torch.zeros(2)]}, "list"),
    ],
    ids=["tensor", "list", "state-dict-list"],
)
def test_restore_rejects_a_malformed_checkpoint(
    mock_statistical_trainable_node, tmp_path, payload, found
):
    pipeline, _ = _fitted_pipeline(mock_statistical_trainable_node)
    weights = tmp_path / "malformed.pt"
    torch.save(payload, weights)

    with pytest.raises(ValueError, match=f"found {found}"):
        pipeline._restore_weights_from_checkpoint(weights)


@pytest.mark.parametrize(
    "content",
    [b"", b"this is not a torch checkpoint"],
    ids=["empty-file", "garbage-bytes"],
)
def test_restore_of_unreadable_bytes_raises_unpickling_error(
    mock_statistical_trainable_node, tmp_path, content
):
    pipeline, _ = _fitted_pipeline(mock_statistical_trainable_node)
    weights = tmp_path / "unreadable.pt"
    weights.write_bytes(content)

    with pytest.raises(pickle.UnpicklingError, match="could not be read"):
        pipeline._restore_weights_from_checkpoint(weights)


@pytest.mark.parametrize("keep", [-64, 30], ids=["tail-cut", "header-only"])
def test_restore_of_a_damaged_archive_raises_unpickling_error(
    mock_statistical_trainable_node, tmp_path, keep
):
    """torch's zip reader raises RuntimeError on a damaged archive; it is the file's fault."""
    pipeline, node = _fitted_pipeline(mock_statistical_trainable_node)
    before = node.fitted_mean.clone()
    _, weights = _save(pipeline, tmp_path)
    weights.write_bytes(weights.read_bytes()[:keep])

    with pytest.raises(pickle.UnpicklingError, match="could not be read"):
        pipeline._restore_weights_from_checkpoint(weights)

    assert torch.equal(node.fitted_mean, before)


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("CUDA error: out of memory"),
        RuntimeError("Attempting to deserialize object on a CUDA device"),
        MemoryError(),
        OSError("disk read failed"),
    ],
    ids=["cuda-runtime", "cuda-device", "memory", "os"],
)
def test_restore_passes_server_side_errors_through(
    mock_statistical_trainable_node, tmp_path, monkeypatch, error
):
    """Errors that are the server's problem, not the checkpoint's, keep their type."""
    pipeline, _ = _fitted_pipeline(mock_statistical_trainable_node)
    _, weights = _save(pipeline, tmp_path)

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(torch, "load", fail)

    with pytest.raises(type(error)) as raised:
        pipeline._restore_weights_from_checkpoint(weights)

    assert raised.value is error


def test_restore_without_state_dict_loads_nothing(
    mock_statistical_trainable_node, tmp_path
):
    """A dict without ``state_dict`` keeps today's behaviour: every node is missing."""
    pipeline, node = _fitted_pipeline(mock_statistical_trainable_node)
    weights = tmp_path / "empty.pt"
    torch.save({}, weights)

    assert pipeline._restore_weights_from_checkpoint(weights) == [node.name]


def test_restore_from_a_file_object_matches_the_path_route(
    mock_statistical_trainable_node, tmp_path
):
    pipeline, node = _fitted_pipeline(mock_statistical_trainable_node)
    config_path, weights = _save(pipeline, tmp_path)
    rebuilt = CuvisPipeline.load_pipeline(config_path)
    rebuilt_node = list(rebuilt.nodes)[0]

    missing = rebuilt._restore_weights_from_checkpoint(io.BytesIO(weights.read_bytes()))

    assert missing == []
    assert torch.equal(rebuilt_node.fitted_mean, node.fitted_mean)
    assert torch.equal(rebuilt_node.fitted_transform, node.fitted_transform)


def test_a_failed_weights_write_keeps_the_previous_weights_beside_the_new_yaml(
    mock_statistical_trainable_node, tmp_path, monkeypatch
):
    """Each file is replaced on its own: the yaml goes first, so it is new when the weights fail."""
    pipeline, _ = _fitted_pipeline(mock_statistical_trainable_node)
    config_path, weights = _save(pipeline, tmp_path)
    old_yaml, old_weights = config_path.read_bytes(), weights.read_bytes()

    def failing_save(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", failing_save)
    pipeline.name = "renamed_before_the_failed_save"
    with pytest.raises(OSError, match="disk full"):
        pipeline.save_to_file(config_path)

    assert weights.read_bytes() == old_weights
    assert config_path.read_bytes() != old_yaml
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "pipeline.pt",
        "pipeline.yaml",
    ]


def test_restore_from_a_missing_path_raises(mock_statistical_trainable_node, tmp_path):
    pipeline, _ = _fitted_pipeline(mock_statistical_trainable_node)

    with pytest.raises(FileNotFoundError):
        pipeline._restore_weights_from_checkpoint(tmp_path / "absent.pt")


def test_load_trainer_state_uses_weights_only(tmp_path, load_kwargs):
    path = tmp_path / "trainer.pt"
    torch.save(
        {
            "metadata": {"epoch": 3},
            "optimizer_state": {"state": {}, "param_groups": [{"lr": 0.1}]},
        },
        path,
    )

    state = CuvisPipeline.load_trainer_state(path)

    assert [kwargs.get("weights_only") for kwargs in load_kwargs] == [True]
    assert state["metadata"] == {"epoch": 3}
    assert state["optimizer_state"]["param_groups"] == [{"lr": 0.1}]


def test_load_trainer_state_refuses_a_non_tensor_object(tmp_path):
    path = tmp_path / "trainer.pt"
    torch.save({"metadata": {"note": _Canary()}}, path)

    with pytest.raises(pickle.UnpicklingError, match="_Canary"):
        CuvisPipeline.load_trainer_state(path)


def test_load_trainer_state_rejects_a_non_dict_checkpoint(tmp_path):
    path = tmp_path / "trainer.pt"
    torch.save(torch.zeros(1), path)

    with pytest.raises(ValueError, match="found Tensor"):
        CuvisPipeline.load_trainer_state(path)
