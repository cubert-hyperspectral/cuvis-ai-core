"""Fast wiring tests for GradientTrainer after the TrainingConfig fold.

These lock the single-config API: scheduler derivation (the fix for the
CLI scheduler-drop bug), seed application in ``fit``, and checkpoint
auto-enable when callbacks are passed explicitly. All are construction- or
mock-level so they run in the ``not slow and not gpu`` gate.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytorch_lightning as pl
import pytest
import torch

from cuvis_ai_core.node.node import Node
from cuvis_ai_core.pipeline.pipeline import CuvisPipeline
from cuvis_ai_core.training.config import (
    CallbacksConfig,
    ModelCheckpointConfig,
    OptimizerConfig,
    SchedulerConfig,
    TrainingConfig,
)
from cuvis_ai_core.training.trainers import GradientTrainer
from cuvis_ai_schemas.enums import ExecutionStage
from cuvis_ai_schemas.pipeline import PortSpec
from cuvis_ai_schemas.training import CalibrationConfig

schemas_training_callbacks = pytest.importorskip("cuvis_ai_schemas.training.callbacks")
needs_weight_averaging_schema = pytest.mark.skipif(
    not hasattr(schemas_training_callbacks, "EMAWeightAveragingConfig"),
    reason="needs a cuvis-ai-schemas with CallbacksConfig.ema_weight_averaging",
)


class _TrainableNode(Node):
    """Minimal node carrying one trainable parameter."""

    INPUT_SPECS = {}
    OUTPUT_SPECS = {"out": PortSpec(dtype=torch.float32, shape=())}

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, **inputs):
        return {"out": self.weight}

    def load(self, params: dict, serial_dir: str) -> None:
        pass


class _LossNode(Node):
    INPUT_SPECS = {"value": PortSpec(dtype=torch.float32, shape=())}
    OUTPUT_SPECS = {"loss": PortSpec(dtype=torch.float32, shape=())}
    EXECUTION_STAGES = {ExecutionStage.TRAIN}

    def forward(self, value, **kwargs):
        return {"loss": value}

    def load(self, params: dict, serial_dir: str) -> None:
        pass


class _MockDataModule(pl.LightningDataModule):
    pass


def _pipeline() -> CuvisPipeline:
    pipeline = CuvisPipeline("wiring")
    source = _TrainableNode()
    loss = _LossNode(name="loss")
    pipeline.connect(source.outputs.out, loss.value)
    return pipeline


def _trainer(training_config: TrainingConfig) -> GradientTrainer:
    return GradientTrainer(
        pipeline=_pipeline(),
        datamodule=_MockDataModule(),
        loss_nodes=[],
        training_config=training_config,
    )


def test_scheduler_and_optimizer_wired_from_training_config():
    """Regression: the single-config constructor derives scheduler + optimizer.

    The pre-fold CLI path never passed ``scheduler_config`` and the optimizer
    carried no scheduler, so the configured LR scheduler was silently dropped.
    """
    cfg = TrainingConfig(
        max_epochs=3,
        optimizer=OptimizerConfig(name="adamw", lr=0.001),
        scheduler=SchedulerConfig(name="cosine", t_max=3),
    )
    trainer = _trainer(cfg)
    assert trainer.scheduler_config is cfg.scheduler
    assert trainer.optimizer_config is cfg.optimizer


def test_configure_optimizers_attaches_scheduler_when_configured():
    """Regression: a configured scheduler reaches Lightning as an lr_scheduler."""
    cfg = TrainingConfig(
        max_epochs=3,
        optimizer=OptimizerConfig(name="adamw", lr=0.001),
        scheduler=SchedulerConfig(name="cosine", t_max=3),
    )
    result = _trainer(cfg).configure_optimizers()
    assert isinstance(result, dict)
    assert "lr_scheduler" in result


def test_configure_optimizers_without_scheduler_returns_bare_optimizer():
    """No scheduler configured -> plain optimizer, no lr_scheduler dict."""
    cfg = TrainingConfig(
        max_epochs=3, optimizer=OptimizerConfig(name="adamw", lr=0.001)
    )
    result = _trainer(cfg).configure_optimizers()
    assert isinstance(result, torch.optim.Optimizer)


def test_fit_seeds_before_training():
    """fit() seeds with the configured value (belt-and-suspenders re-seed)."""
    cfg = TrainingConfig(seed=1234, max_epochs=1)
    trainer = _trainer(cfg)
    with (
        patch("cuvis_ai_core.training.trainers.pl.Trainer") as mock_trainer_cls,
        patch("cuvis_ai_core.training.trainers.pl.seed_everything") as mock_seed,
    ):
        mock_trainer_cls.return_value = MagicMock()
        trainer.fit()
    mock_seed.assert_called_once()
    assert mock_seed.call_args.args[0] == 1234


def test_fit_enables_checkpointing_with_explicit_callbacks():
    """Regression: an explicit callback list still auto-enables checkpointing.

    The gRPC path passes a callback list (progress stream); the checkpoint
    auto-enable must not be skipped just because callbacks were supplied.
    """
    cfg = TrainingConfig(
        max_epochs=1,
        callbacks=CallbacksConfig(checkpoint=ModelCheckpointConfig(monitor="val_loss")),
    )
    trainer = GradientTrainer(
        pipeline=_pipeline(),
        datamodule=_MockDataModule(),
        loss_nodes=[],
        training_config=cfg,
        callbacks=[pl.callbacks.Callback()],
    )
    with patch("cuvis_ai_core.training.trainers.pl.Trainer") as mock_trainer_cls:
        mock_trainer_cls.return_value = MagicMock()
        trainer.fit()
    kwargs = mock_trainer_cls.call_args.kwargs
    assert kwargs["enable_checkpointing"] is True
    assert kwargs["callbacks"][: len(trainer.callbacks)] == trainer.callbacks


def test_test_without_fit_lazily_builds_trainer_and_drops_best():
    """test() without a prior fit() builds a trainer from the config, and the
    'best' default degrades to None (no ModelCheckpoint ever ran, so Lightning
    would otherwise error on ckpt_path='best')."""
    trainer = _trainer(TrainingConfig(max_epochs=1))
    with patch("cuvis_ai_core.training.trainers.pl.Trainer") as mock_trainer_cls:
        inst = MagicMock()
        mock_trainer_cls.return_value = inst
        trainer.test()
    mock_trainer_cls.assert_called_once()
    assert inst.test.call_args.kwargs["ckpt_path"] is None


def test_test_without_fit_honors_explicit_ckpt_path():
    """An explicit ckpt_path survives the lazy-construction path untouched."""
    trainer = _trainer(TrainingConfig(max_epochs=1))
    with patch("cuvis_ai_core.training.trainers.pl.Trainer") as mock_trainer_cls:
        inst = MagicMock()
        mock_trainer_cls.return_value = inst
        trainer.test(ckpt_path="epoch01.ckpt")
    assert inst.test.call_args.kwargs["ckpt_path"] == "epoch01.ckpt"


def test_validate_without_fit_lazily_builds_trainer():
    """validate() without a prior fit() no longer raises; it evaluates the
    current model state with a config-built trainer."""
    trainer = _trainer(TrainingConfig(max_epochs=1))
    with patch("cuvis_ai_core.training.trainers.pl.Trainer") as mock_trainer_cls:
        inst = MagicMock()
        mock_trainer_cls.return_value = inst
        trainer.validate()
    mock_trainer_cls.assert_called_once()
    assert inst.validate.call_args.kwargs["ckpt_path"] is None


def test_test_after_fit_reuses_trainer_and_keeps_best_default():
    """Fit-first flow unchanged: the fit() trainer is reused (no rebuild) and
    the 'best' checkpoint default is preserved."""
    trainer = _trainer(TrainingConfig(max_epochs=1))
    with patch("cuvis_ai_core.training.trainers.pl.Trainer") as mock_trainer_cls:
        inst = MagicMock()
        mock_trainer_cls.return_value = inst
        trainer.fit()
        trainer.test()
    mock_trainer_cls.assert_called_once()
    assert inst.test.call_args.kwargs["ckpt_path"] == "best"


def test_fit_builds_callbacks_from_config_and_logs_early_stopping():
    """With no explicit callbacks, fit() builds them from the config, and an
    early-stopping entry is logged. Covers the config-callbacks branch and the
    early-stopping log line."""
    from cuvis_ai_schemas.training.callbacks import EarlyStoppingConfig

    cfg = TrainingConfig(
        max_epochs=1,
        callbacks=CallbacksConfig(
            early_stopping=[EarlyStoppingConfig(monitor="val_loss")],
        ),
    )
    trainer = _trainer(cfg)  # no explicit callbacks -> they come from the config
    with patch("cuvis_ai_core.training.trainers.pl.Trainer") as mock_trainer_cls:
        mock_trainer_cls.return_value = MagicMock()
        trainer.fit()
    # callbacks were derived from the config (not an explicitly-passed list).
    assert "callbacks" in mock_trainer_cls.call_args.kwargs


def _checkpoint_callback(path, monitor="val/x", score=0.9):
    from types import SimpleNamespace

    return SimpleNamespace(
        best_model_path=str(path), monitor=monitor, best_model_score=torch.tensor(score)
    )


def _live_weight(trainer: GradientTrainer) -> float:
    return float(next(p for n in trainer.pipeline.nodes() for p in n.parameters()))


def test_load_best_checkpoint_without_a_trainer_keeps_the_final_epoch():
    trainer = _trainer(TrainingConfig())

    restored = trainer.load_best_checkpoint()

    assert restored.restored is False
    assert restored.reason == "no checkpoint callback"
    assert _live_weight(trainer) == 1.0


def test_load_best_checkpoint_loads_the_file_into_the_live_nodes(tmp_path):
    from types import SimpleNamespace

    trainer = _trainer(TrainingConfig())
    state = {
        key: torch.full_like(value, 2.0) for key, value in trainer.state_dict().items()
    }
    path = tmp_path / "best.ckpt"
    torch.save({"state_dict": state, "epoch": 4}, path)
    trainer.trainer = SimpleNamespace(checkpoint_callback=_checkpoint_callback(path))

    restored = trainer.load_best_checkpoint()

    assert restored.restored is True
    assert (restored.path, restored.epoch, restored.monitor) == (str(path), 4, "val/x")
    assert restored.score == pytest.approx(0.9)
    assert _live_weight(trainer) == 2.0  # the pipeline nodes share the modules


def test_load_best_checkpoint_refuses_a_foreign_state_dict(tmp_path):
    from types import SimpleNamespace

    trainer = _trainer(TrainingConfig())
    state = {
        key: torch.full_like(value, 2.0) for key, value in trainer.state_dict().items()
    }

    extra = tmp_path / "extra.ckpt"
    torch.save({"state_dict": {**state, "stray": torch.zeros(1)}, "epoch": 1}, extra)
    trainer.trainer = SimpleNamespace(checkpoint_callback=_checkpoint_callback(extra))
    refused = trainer.load_best_checkpoint()
    assert refused.restored is False and refused.reason.startswith("checkpoint keys")

    shaped = tmp_path / "shaped.ckpt"
    torch.save(
        {"state_dict": {key: torch.zeros(3) for key in state}, "epoch": 1}, shaped
    )
    trainer.trainer = SimpleNamespace(checkpoint_callback=_checkpoint_callback(shaped))
    refused = trainer.load_best_checkpoint()
    assert refused.restored is False and refused.reason.startswith("shape mismatch")

    missing = tmp_path / "missing.ckpt"
    trainer.trainer = SimpleNamespace(checkpoint_callback=_checkpoint_callback(missing))
    assert trainer.load_best_checkpoint().reason == "no checkpoint was saved"
    assert _live_weight(trainer) == 1.0


@needs_weight_averaging_schema
def test_load_best_checkpoint_warns_when_averaging_state_is_missing_from_the_file(
    tmp_path,
):
    """save_weights_only=True drops Lightning's "callbacks" dict, so a checkpoint
    from an evaluate_with: averaged run can lack the weight-averaging state
    load_best_checkpoint needs; the live weights are used, and that has to be said,
    not left silent."""
    from loguru import logger

    from cuvis_ai_schemas.training.callbacks import (
        CallbacksConfig,
        EMAWeightAveragingConfig,
    )

    trainer = _trainer(
        TrainingConfig(
            callbacks=CallbacksConfig(
                ema_weight_averaging=EMAWeightAveragingConfig(evaluate_with="averaged")
            )
        )
    )
    state = {
        key: torch.full_like(value, 2.0) for key, value in trainer.state_dict().items()
    }
    path = tmp_path / "weights_only.ckpt"
    torch.save({"state_dict": state, "epoch": 1}, path)  # no "callbacks" key
    trainer.trainer = SimpleNamespace(checkpoint_callback=_checkpoint_callback(path))

    messages: list[str] = []
    handle = logger.add(lambda m: messages.append(m.record["message"]), level="WARNING")
    try:
        restored = trainer.load_best_checkpoint()
    finally:
        logger.remove(handle)

    assert restored.restored is True
    assert _live_weight(trainer) == 2.0  # the live weights, not an average
    assert (
        len(messages) == 1
        and "live weights" in messages[0]
        and path.name in messages[0]
    )


def test_load_best_checkpoint_without_averaging_stays_quiet(tmp_path):
    """No averaging block (with or without the schemas field, which core reads
    through getattr) and no averaging state: the best checkpoint's live weights
    load and nothing about averaging is logged."""
    from loguru import logger

    trainer = _trainer(TrainingConfig())
    path = tmp_path / "plain.ckpt"
    torch.save(
        {
            "state_dict": {
                key: torch.full_like(value, 2.0)
                for key, value in trainer.state_dict().items()
            },
            "epoch": 1,
        },
        path,
    )
    trainer.trainer = SimpleNamespace(checkpoint_callback=_checkpoint_callback(path))

    messages: list[str] = []
    handle = logger.add(lambda m: messages.append(m.record["message"]), level="WARNING")
    try:
        restored = trainer.load_best_checkpoint()
    finally:
        logger.remove(handle)

    assert restored.restored is True
    assert _live_weight(trainer) == 2.0
    assert messages == []


def _checkpoint_with_average(
    trainer: GradientTrainer, path, *, evaluate_with: str, updates: int, extra=None
):
    """Write a checkpoint whose live weights are 2.0 and whose saved average is 9.0."""
    from cuvis_ai_core.training.weight_averaging import (
        WEIGHT_AVERAGING_STATE_KEY,
        tensors_to_average,
    )

    averaged = {
        name: torch.full_like(value, 9.0)
        for name, value in tensors_to_average(trainer).items()
    }
    averaged.update(extra or {})
    torch.save(
        {
            "state_dict": {
                key: torch.full_like(value, 2.0)
                for key, value in trainer.state_dict().items()
            },
            "epoch": 1,
            "callbacks": {
                WEIGHT_AVERAGING_STATE_KEY: {
                    "averaged": averaged,
                    "updates": updates,
                    "last_step": updates,
                    "evaluate_with": evaluate_with,
                    "pending_epoch_update": False,
                }
            },
        },
        path,
    )


@needs_weight_averaging_schema
@pytest.mark.parametrize(
    ("evaluate_with", "updates", "expected"),
    [("averaged", 3, 9.0), ("live", 3, 2.0), ("averaged", 0, 2.0)],
    ids=["evaluated_average", "evaluated_live", "never_updated"],
)
def test_load_best_checkpoint_applies_the_saved_average_only_when_it_was_evaluated(
    tmp_path, evaluate_with: str, updates: int, expected: float
):
    """The best checkpoint was chosen by its average's metrics only under
    evaluate_with: averaged with at least one update; otherwise its live weights
    stay on the pipeline."""
    from cuvis_ai_schemas.training.callbacks import (
        CallbacksConfig,
        EMAWeightAveragingConfig,
    )

    trainer = _trainer(
        TrainingConfig(
            callbacks=CallbacksConfig(
                ema_weight_averaging=EMAWeightAveragingConfig(
                    evaluate_with=evaluate_with
                )
            )
        )
    )
    path = tmp_path / "best.ckpt"
    _checkpoint_with_average(
        trainer, path, evaluate_with=evaluate_with, updates=updates
    )
    trainer.trainer = SimpleNamespace(checkpoint_callback=_checkpoint_callback(path))

    restored = trainer.load_best_checkpoint()

    assert restored.restored is True
    assert _live_weight(trainer) == expected


@needs_weight_averaging_schema
def test_load_best_checkpoint_warns_when_the_saved_average_names_a_missing_tensor(
    tmp_path,
):
    """A pipeline that changed since the checkpoint was written: the matching
    averaged tensors are applied, the extra name is reported."""
    from loguru import logger

    from cuvis_ai_schemas.training.callbacks import (
        CallbacksConfig,
        EMAWeightAveragingConfig,
    )

    trainer = _trainer(
        TrainingConfig(
            callbacks=CallbacksConfig(ema_weight_averaging=EMAWeightAveragingConfig())
        )
    )
    path = tmp_path / "best.ckpt"
    _checkpoint_with_average(
        trainer,
        path,
        evaluate_with="averaged",
        updates=3,
        extra={"ghost_param": torch.zeros(1)},
    )
    trainer.trainer = SimpleNamespace(checkpoint_callback=_checkpoint_callback(path))

    messages: list[str] = []
    handle = logger.add(lambda m: messages.append(m.record["message"]), level="WARNING")
    try:
        trainer.load_best_checkpoint()
    finally:
        logger.remove(handle)

    assert _live_weight(trainer) == 9.0
    assert (
        len(messages) == 1 and "ghost_param" in messages[0] and path.name in messages[0]
    )


def test_build_trainer_installs_the_runtime_callbacks_once():
    """Every fit gets the memory log and the post-fit lifecycle, also a direct fit();
    an explicit PostFitCallback (the gRPC one with its queue sink) is not doubled."""
    from cuvis_ai_core.training.callbacks import CudaMemoryLogCallback
    from cuvis_ai_core.training.post_fit import PostFitCallback

    plain = _trainer(TrainingConfig(max_epochs=1))
    with patch("cuvis_ai_core.training.trainers.pl.Trainer") as mock_trainer_cls:
        mock_trainer_cls.return_value = MagicMock()
        plain.fit()
    callbacks = mock_trainer_cls.call_args.kwargs["callbacks"]
    assert sum(isinstance(c, PostFitCallback) for c in callbacks) == 1
    assert sum(isinstance(c, CudaMemoryLogCallback) for c in callbacks) == 1

    own = PostFitCallback()
    explicit = GradientTrainer(
        pipeline=_pipeline(),
        datamodule=_MockDataModule(),
        loss_nodes=[],
        training_config=TrainingConfig(max_epochs=1),
        callbacks=[own],
    )
    with patch("cuvis_ai_core.training.trainers.pl.Trainer") as mock_trainer_cls:
        mock_trainer_cls.return_value = MagicMock()
        explicit.fit()
    callbacks = mock_trainer_cls.call_args.kwargs["callbacks"]
    assert [c for c in callbacks if isinstance(c, PostFitCallback)] == [own]
    assert sum(isinstance(c, CudaMemoryLogCallback) for c in callbacks) == 1


def test_build_runtime_callbacks_carries_the_sink_and_the_stop_event():
    import threading

    from cuvis_ai_core.training.callbacks import (
        CudaCacheReleaseCallback,
        build_runtime_callbacks,
    )
    from cuvis_ai_core.training.post_fit import PostFitCallback

    stop = threading.Event()

    def sink(event) -> None:
        pass

    callbacks = build_runtime_callbacks(
        TrainingConfig(release_cuda_cache_on_validation=True),
        emit=sink,
        stop_event=stop,
    )
    post_fit = next(c for c in callbacks if isinstance(c, PostFitCallback))
    assert post_fit.emit is sink and post_fit.stop_event is stop
    assert post_fit.release_cuda_cache is True
    assert any(isinstance(c, CudaCacheReleaseCallback) for c in callbacks)
    assert (
        next(
            c for c in build_runtime_callbacks(None) if isinstance(c, PostFitCallback)
        ).release_cuda_cache
        is False
    )


def test_fit_gives_the_runtime_post_fit_callback_the_trainrun_block():
    from cuvis_ai_core.training.post_fit import PostFitCallback

    block = CalibrationConfig(objective="recall", target=0.9)
    trainer = GradientTrainer(
        pipeline=_pipeline(),
        datamodule=_MockDataModule(),
        loss_nodes=[],
        training_config=TrainingConfig(max_epochs=1),
        calibration=block,
    )
    with patch("cuvis_ai_core.training.trainers.pl.Trainer") as mock_trainer_cls:
        mock_trainer_cls.return_value = MagicMock()
        trainer.fit()
    callbacks = mock_trainer_cls.call_args.kwargs["callbacks"]
    (post_fit,) = [c for c in callbacks if isinstance(c, PostFitCallback)]
    assert post_fit.calibration is block


@needs_weight_averaging_schema
def test_build_trainer_puts_the_averaging_callback_before_an_explicit_post_fit_callback():
    """restore-trainrun and the gRPC service pass their own PostFitCallback in
    self.callbacks; the runtime EMAWeightAveragingCallback must still land before it,
    or the post-fit restore/calibrate/evaluate is overwritten by the end-of-training
    average."""
    from cuvis_ai_core.training.post_fit import PostFitCallback
    from cuvis_ai_core.training.weight_averaging import EMAWeightAveragingCallback
    from cuvis_ai_schemas.training.callbacks import (
        CallbacksConfig,
        EMAWeightAveragingConfig,
    )

    own = PostFitCallback()
    trainer = GradientTrainer(
        pipeline=_pipeline(),
        datamodule=_MockDataModule(),
        loss_nodes=[],
        training_config=TrainingConfig(
            max_epochs=1,
            callbacks=CallbacksConfig(ema_weight_averaging=EMAWeightAveragingConfig()),
        ),
        callbacks=[own],
    )
    with patch("cuvis_ai_core.training.trainers.pl.Trainer") as mock_trainer_cls:
        mock_trainer_cls.return_value = MagicMock()
        trainer.fit()
    callbacks = mock_trainer_cls.call_args.kwargs["callbacks"]
    kinds = [type(c) for c in callbacks]
    assert EMAWeightAveragingCallback in kinds
    assert kinds.index(EMAWeightAveragingCallback) < kinds.index(PostFitCallback)


@pytest.mark.parametrize("method", ["validate", "test"])
def test_evaluation_loads_a_lightning_checkpoint_with_weights_only(method):
    """A ckpt_path (restore-trainrun --checkpoint-path) never unpickles arbitrary objects.

    Lightning leaves weights_only to torch's default, which an environment variable can
    turn off; the trainer asks for it explicitly.
    """
    trainer = _trainer(TrainingConfig(max_epochs=1))
    with patch("cuvis_ai_core.training.trainers.pl.Trainer") as mock_trainer_cls:
        inst = MagicMock()
        mock_trainer_cls.return_value = inst
        getattr(trainer, method)(ckpt_path="epoch01.ckpt")
    assert getattr(inst, method).call_args.kwargs["weights_only"] is True


@needs_weight_averaging_schema
@pytest.mark.parametrize("source", ["config", "caller"])
def test_build_trainer_refuses_weights_only_checkpoints_with_averaged_evaluation(
    tmp_path, source: str
):
    """save_weights_only=True drops the callback state, so with evaluate_with:
    averaged the best checkpoint would restore weights that were never validated.
    The fit refuses before it starts, for a configured and a caller's ModelCheckpoint."""
    from pytorch_lightning.callbacks import ModelCheckpoint

    from cuvis_ai_schemas.training.callbacks import EMAWeightAveragingConfig

    checkpoint = ModelCheckpointConfig(
        dirpath=str(tmp_path), monitor="val_loss", save_weights_only=True
    )
    trainer = GradientTrainer(
        pipeline=_pipeline(),
        datamodule=_MockDataModule(),
        loss_nodes=[],
        training_config=TrainingConfig(
            max_epochs=1,
            callbacks=CallbacksConfig(
                ema_weight_averaging=EMAWeightAveragingConfig(),
                checkpoint=checkpoint if source == "config" else None,
            ),
        ),
        callbacks=(
            [ModelCheckpoint(dirpath=str(tmp_path), save_weights_only=True)]
            if source == "caller"
            else None
        ),
    )
    with patch("cuvis_ai_core.training.trainers.pl.Trainer") as mock_trainer_cls:
        with pytest.raises(ValueError, match="save_weights_only"):
            trainer.fit()
    mock_trainer_cls.assert_not_called()


@needs_weight_averaging_schema
def test_build_trainer_allows_weights_only_checkpoints_with_live_evaluation(tmp_path):
    """With evaluate_with: live the checkpoints were chosen by the live weights, which
    a weights-only checkpoint keeps, so nothing is refused."""
    from cuvis_ai_schemas.training.callbacks import EMAWeightAveragingConfig

    trainer = _trainer(
        TrainingConfig(
            max_epochs=1,
            callbacks=CallbacksConfig(
                ema_weight_averaging=EMAWeightAveragingConfig(evaluate_with="live"),
                checkpoint=ModelCheckpointConfig(
                    dirpath=str(tmp_path), monitor="val_loss", save_weights_only=True
                ),
            ),
        )
    )
    with patch("cuvis_ai_core.training.trainers.pl.Trainer") as mock_trainer_cls:
        mock_trainer_cls.return_value = MagicMock()
        trainer.fit()
    mock_trainer_cls.assert_called_once()


@needs_weight_averaging_schema
@pytest.mark.parametrize("method", ["validate", "test"])
def test_evaluation_without_a_fit_does_not_refuse_weights_only_checkpoints(
    tmp_path, method: str
):
    """The refusal guards a fit; a standalone validate() or test() (restore-trainrun's
    validate and test modes) trains and saves nothing, so the same trainrun config
    evaluates."""
    from cuvis_ai_schemas.training.callbacks import EMAWeightAveragingConfig

    trainer = _trainer(
        TrainingConfig(
            max_epochs=1,
            callbacks=CallbacksConfig(
                ema_weight_averaging=EMAWeightAveragingConfig(),
                checkpoint=ModelCheckpointConfig(
                    dirpath=str(tmp_path), monitor="val_loss", save_weights_only=True
                ),
            ),
        )
    )
    with patch("cuvis_ai_core.training.trainers.pl.Trainer") as mock_trainer_cls:
        mock_trainer_cls.return_value = MagicMock()
        getattr(trainer, method)()
    mock_trainer_cls.assert_called_once()
