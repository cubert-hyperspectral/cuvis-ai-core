"""Weight averaging of the trained weights (``training.callbacks.ema_weight_averaging``,
``EMAWeightAveragingCallback``).

The update is checked against ``torch.optim.swa_utils.AveragedModel`` with the same
average function, the timing against a stand-in trainer matching Lightning's own
``EMAWeightAveraging`` step and epoch predicates, the deferred epoch-end update and its
checkpoint mark, the evaluation swap, the final application and the checkpoint state. A
real CPU fit checks that the post-fit restore puts the average saved with the best
checkpoint on the pipeline.
"""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace

import pytest
import pytorch_lightning as pl
import torch
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import DataLoader

from cuvis_ai_core.node.node import Node
from cuvis_ai_core.pipeline.pipeline import CuvisPipeline
from cuvis_ai_core.training.callbacks import build_runtime_callbacks
from cuvis_ai_core.training.post_fit import PostFitCallback
from cuvis_ai_core.training.weight_averaging import (
    WEIGHT_AVERAGING_STATE_KEY,
    EMAWeightAveragingCallback,
    tensors_to_average,
)
from cuvis_ai_schemas.enums import ExecutionStage
from cuvis_ai_schemas.pipeline import PortSpec

pytestmark = pytest.mark.unit

schemas_training_callbacks = pytest.importorskip("cuvis_ai_schemas.training.callbacks")
needs_weight_averaging_schema = pytest.mark.skipif(
    not hasattr(schemas_training_callbacks, "EMAWeightAveragingConfig"),
    reason="needs a cuvis-ai-schemas with CallbacksConfig.ema_weight_averaging",
)


def _config(**overrides):
    values = {
        "decay": 0.993,
        "decay_warmup_tau": 100.0,
        "update_every_n_steps": 1,
        "update_starting_at_step": None,
        "update_starting_at_epoch": None,
        "evaluate_with": "averaged",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _model() -> torch.nn.Module:
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.BatchNorm1d(4))


@torch.no_grad()
def _train_step(model: torch.nn.Module) -> None:
    for p in model.parameters():
        p.add_(torch.randn_like(p))
    model[1].running_mean.add_(0.5)


def _start(
    callback: EMAWeightAveragingCallback, model: torch.nn.Module
) -> SimpleNamespace:
    trainer = SimpleNamespace(global_step=0, current_epoch=0)
    callback.on_fit_start(trainer, model)
    return trainer


def _optimizer_step(callback, trainer, model, steps: int = 1) -> None:
    """One optimizer step: weights change, global_step moves, the batch ends."""
    _train_step(model)
    trainer.global_step += steps
    callback.on_train_batch_end(trainer, model, None, None, 0)


def _floats(module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in tensors_to_average(module).items()}


def test_update_matches_averaged_model_with_the_same_rule() -> None:
    decay, tau = 0.993, 100.0

    def avg_fn(averaged, live, num_averaged):
        n = int(num_averaged) + 1
        d = decay * (1 - math.exp(-n / tau))
        return averaged * d + live * (1.0 - d)

    model = _model()
    reference = AveragedModel(model, use_buffers=True, avg_fn=avg_fn)
    callback = EMAWeightAveragingCallback(_config(decay=decay, decay_warmup_tau=tau))
    trainer = _start(callback, model)
    for _ in range(5):
        _optimizer_step(callback, trainer, model)
        reference.update_parameters(model)
    expected = {
        k: v for k, v in reference.module.state_dict().items() if v.is_floating_point()
    }
    assert set(callback.averaged) == set(expected)
    for name, value in callback.averaged.items():
        assert torch.allclose(value, expected[name], atol=1e-6), name
    assert callback.updates == 5


def test_first_update_copies_and_constant_decay_without_tau() -> None:
    model = _model()
    callback = EMAWeightAveragingCallback(_config(decay=0.5, decay_warmup_tau=0.0))
    trainer = _start(callback, model)
    _optimizer_step(callback, trainer, model)
    assert all(torch.equal(callback.averaged[k], v) for k, v in _floats(model).items())
    before = {k: v.clone() for k, v in callback.averaged.items()}
    _optimizer_step(callback, trainer, model)
    live = _floats(model)
    for k, v in callback.averaged.items():
        assert torch.allclose(v, 0.5 * before[k] + 0.5 * live[k])


@pytest.mark.parametrize("decay", [0.5, 1.0])
def test_minus_infinity_in_a_float_buffer_stays_minus_infinity(decay) -> None:
    """A float buffer with -inf entries (an attention mask) keeps them through every
    update; an interpolation turns equal -inf entries into NaN."""
    model = _model()
    mask = torch.tensor([0.0, -math.inf])
    model.register_buffer("mask", mask.clone())
    callback = EMAWeightAveragingCallback(_config(decay=decay, decay_warmup_tau=0.0))
    trainer = _start(callback, model)
    for _ in range(3):
        _optimizer_step(callback, trainer, model)

    assert callback.updates == 3
    assert torch.equal(callback.averaged["mask"], mask)


def test_one_update_per_optimizer_step_not_per_batch() -> None:
    model = _model()
    callback = EMAWeightAveragingCallback(_config())
    trainer = _start(callback, model)
    _optimizer_step(callback, trainer, model)
    for _ in range(3):  # gradient accumulation: batches without an optimizer step
        callback.on_train_batch_end(trainer, model, None, None, 0)
    assert callback.updates == 1
    _optimizer_step(callback, trainer, model)
    assert callback.updates == 2


# -- step index and cadence, matching Lightning's EMAWeightAveraging exactly ----------


def test_update_every_n_steps_follows_lightnings_zero_based_step_index() -> None:
    """step_idx = global_step - 1; update when update_every_n_steps > 0 and
    step_idx % update_every_n_steps == 0. With interval 2, updates follow optimizer
    steps 1, 3, 5 (one-based), i.e. step_idx 0, 2, 4."""
    model = _model()
    callback = EMAWeightAveragingCallback(_config(update_every_n_steps=2))
    trainer = _start(callback, model)
    _optimizer_step(callback, trainer, model)  # step 1 -> step_idx 0: update
    assert callback.updates == 1
    _optimizer_step(callback, trainer, model)  # step 2 -> step_idx 1: skipped
    assert callback.updates == 1
    _optimizer_step(callback, trainer, model)  # step 3 -> step_idx 2: update
    assert callback.updates == 2
    _optimizer_step(callback, trainer, model)  # step 4 -> step_idx 3: skipped
    assert callback.updates == 2
    _optimizer_step(callback, trainer, model)  # step 5 -> step_idx 4: update
    assert callback.updates == 3


def test_update_every_n_steps_zero_disables_step_updates() -> None:
    model = _model()
    callback = EMAWeightAveragingCallback(
        _config(update_every_n_steps=0, update_starting_at_epoch=0)
    )
    trainer = _start(callback, model)
    for _ in range(4):
        _optimizer_step(callback, trainer, model)
    assert callback.updates == 0


def test_update_starting_at_step_withholds_earlier_steps() -> None:
    model = _model()
    callback = EMAWeightAveragingCallback(_config(update_starting_at_step=2))
    trainer = _start(callback, model)
    _optimizer_step(callback, trainer, model)  # step_idx 0 < 2: withheld
    assert callback.updates == 0
    _optimizer_step(callback, trainer, model)  # step_idx 1 < 2: withheld
    assert callback.updates == 0
    _optimizer_step(callback, trainer, model)  # step_idx 2 >= 2: update
    assert callback.updates == 1


# -- deferred epoch-end update ---------------------------------------------------------


def test_epoch_end_only_marks_the_update_pending() -> None:
    """on_train_epoch_end must not touch the average directly; the update lands at the
    next epoch start (or on_train_end for the last epoch)."""
    model = _model()
    callback = EMAWeightAveragingCallback(_config(update_starting_at_epoch=0))
    trainer = _start(callback, model)
    before = {k: v.clone() for k, v in callback.averaged.items()}
    trainer.current_epoch = 0
    callback.on_train_epoch_end(trainer, model)
    assert callback.updates == 0
    assert all(torch.equal(callback.averaged[k], before[k]) for k in before)
    trainer.current_epoch = 1
    callback.on_train_epoch_start(trainer, model)
    assert callback.updates == 1


def test_epoch_end_eligibility_uses_the_epoch_that_just_ended() -> None:
    model = _model()
    callback = EMAWeightAveragingCallback(
        _config(update_every_n_steps=0, update_starting_at_epoch=2)
    )
    trainer = _start(callback, model)
    trainer.current_epoch = 0
    callback.on_train_epoch_end(trainer, model)  # epoch 0 < 2: not eligible
    trainer.current_epoch = 1
    callback.on_train_epoch_start(trainer, model)
    assert callback.updates == 0

    trainer.current_epoch = 1
    callback.on_train_epoch_end(trainer, model)  # epoch 1 < 2: not eligible
    trainer.current_epoch = 2
    callback.on_train_epoch_start(trainer, model)
    assert callback.updates == 0

    trainer.current_epoch = 2
    callback.on_train_epoch_end(trainer, model)  # epoch 2 >= 2: eligible
    trainer.current_epoch = 3
    callback.on_train_epoch_start(trainer, model)
    assert callback.updates == 1


def test_update_starting_at_epoch_none_never_marks_pending() -> None:
    model = _model()
    callback = EMAWeightAveragingCallback(_config(update_starting_at_epoch=None))
    trainer = _start(callback, model)
    trainer.current_epoch = 0
    callback.on_train_epoch_end(trainer, model)
    trainer.current_epoch = 1
    callback.on_train_epoch_start(trainer, model)
    assert callback.updates == 0


def test_last_epoch_pending_update_flushes_on_train_end() -> None:
    """The last epoch has no following on_train_epoch_start; on_train_end applies it."""
    model = _model()
    callback = EMAWeightAveragingCallback(
        _config(update_every_n_steps=0, update_starting_at_epoch=0)
    )
    trainer = _start(callback, model)
    trainer.current_epoch = 0
    callback.on_train_epoch_end(trainer, model)
    assert callback.updates == 0
    callback.on_train_end(trainer, model)
    assert callback.updates == 1


def test_a_second_epoch_end_before_the_next_start_does_not_double_mark() -> None:
    """Guards that on_train_epoch_end only ever marks one pending update."""
    model = _model()
    callback = EMAWeightAveragingCallback(
        _config(update_every_n_steps=0, update_starting_at_epoch=0)
    )
    trainer = _start(callback, model)
    trainer.current_epoch = 0
    callback.on_train_epoch_end(trainer, model)
    trainer.current_epoch = 1
    callback.on_train_epoch_start(trainer, model)
    assert callback.updates == 1
    # on_train_epoch_start with nothing pending must not update again
    trainer.current_epoch = 2
    callback.on_train_epoch_start(trainer, model)
    assert callback.updates == 1


def test_checkpoint_holds_the_validated_average_not_a_pending_one() -> None:
    """A checkpoint written at validation end (on_validation_epoch_end restores the
    live weights) must not carry a since-updated average; the pending mark keeps the
    update out of the averaged tensors until the next epoch start consumes it."""
    model = _model()
    callback = EMAWeightAveragingCallback(
        _config(decay=0.5, decay_warmup_tau=0.0, update_starting_at_epoch=0)
    )
    trainer = _start(callback, model)
    _optimizer_step(callback, trainer, model)  # a real average exists before validation
    before_validated = {k: v.clone() for k, v in callback.averaged.items()}
    _train_step(model)  # the live weights move again, the average does not follow yet
    # validation runs on the (still unchanged) average, then the checkpoint is written
    callback.on_validation_epoch_start(trainer, model)
    validated_average = {k: v.clone() for k, v in _floats(model).items()}
    callback.on_validation_epoch_end(trainer, model)
    # now the epoch ends and the update is marked pending, not applied
    trainer.current_epoch = 0
    callback.on_train_epoch_end(trainer, model)
    state = callback.state_dict()
    assert all(
        torch.equal(state["averaged"][k], before_validated[k]) for k in before_validated
    )
    assert all(
        torch.equal(state["averaged"][k], validated_average[k])
        for k in validated_average
    )
    assert state["pending_epoch_update"] is True


# -- resume with a pending mark ---------------------------------------------------------


def test_resume_with_a_pending_update_applies_it_exactly_once() -> None:
    model = _model()
    callback = EMAWeightAveragingCallback(
        _config(
            decay=0.5,
            decay_warmup_tau=0.0,
            update_every_n_steps=0,
            update_starting_at_epoch=0,
        )
    )
    trainer = _start(callback, model)
    _train_step(model)
    trainer.current_epoch = 0
    callback.on_train_epoch_end(trainer, model)
    state = callback.state_dict()
    assert state["pending_epoch_update"] is True

    resumed = EMAWeightAveragingCallback(
        _config(
            decay=0.5,
            decay_warmup_tau=0.0,
            update_every_n_steps=0,
            update_starting_at_epoch=0,
        )
    )
    resumed.load_state_dict(state)
    resume_trainer = SimpleNamespace(global_step=0, current_epoch=1)
    resumed.on_fit_start(resume_trainer, copy.deepcopy(model))
    assert resumed.updates == state["updates"]
    resume_trainer.current_epoch = 1
    resumed.on_train_epoch_start(resume_trainer, model)
    assert resumed.updates == state["updates"] + 1
    # a second start with nothing freshly pending must not update again
    resume_trainer.current_epoch = 2
    resumed.on_train_epoch_start(resume_trainer, model)
    assert resumed.updates == state["updates"] + 1


def test_resume_without_a_pending_update_does_not_update_at_the_next_start() -> None:
    model = _model()
    callback = EMAWeightAveragingCallback(_config(decay=0.5, decay_warmup_tau=0.0))
    trainer = _start(callback, model)
    _optimizer_step(callback, trainer, model)
    state = callback.state_dict()
    assert state["pending_epoch_update"] is False

    resumed = EMAWeightAveragingCallback(_config(decay=0.5, decay_warmup_tau=0.0))
    resumed.load_state_dict(state)
    resume_trainer = SimpleNamespace(global_step=1, current_epoch=1)
    resumed.on_fit_start(resume_trainer, copy.deepcopy(model))
    updates_after_resume = resumed.updates
    resume_trainer.current_epoch = 1
    resumed.on_train_epoch_start(resume_trainer, model)
    assert resumed.updates == updates_after_resume


def test_validation_runs_on_the_average_and_restores_the_live_weights() -> None:
    model = _model()
    callback = EMAWeightAveragingCallback(_config(decay=0.5, decay_warmup_tau=0.0))
    trainer = _start(callback, model)
    _optimizer_step(callback, trainer, model)
    _optimizer_step(callback, trainer, model)
    live = _floats(model)
    callback.on_validation_epoch_start(trainer, model)
    assert all(
        torch.equal(_floats(model)[k], callback.averaged[k]) for k in callback.averaged
    )
    callback.on_validation_epoch_end(trainer, model)
    assert all(torch.equal(_floats(model)[k], live[k]) for k in live)


def test_no_swap_before_the_first_update_or_with_live_evaluation() -> None:
    model = _model()
    fresh = EMAWeightAveragingCallback(_config())
    trainer = _start(fresh, model)
    fresh.on_validation_epoch_start(
        trainer, model
    )  # sanity check: nothing averaged yet
    assert fresh._live_backup is None
    on_live = EMAWeightAveragingCallback(_config(evaluate_with="live"))
    trainer = _start(on_live, model)
    _optimizer_step(on_live, trainer, model)
    live = _floats(model)
    on_live.on_validation_epoch_start(trainer, model)
    assert all(torch.equal(_floats(model)[k], live[k]) for k in live)


def test_live_evaluation_keeps_the_live_weights_in_test_and_on_failure() -> None:
    """With evaluate_with: live there is no swap to undo: a test pass and a failed
    validation both leave the live weights on the module."""
    model = _model()
    callback = EMAWeightAveragingCallback(
        _config(decay=0.5, decay_warmup_tau=0.0, evaluate_with="live")
    )
    trainer = _start(callback, model)
    _optimizer_step(callback, trainer, model)
    _optimizer_step(callback, trainer, model)
    live = _floats(model)

    callback.on_test_epoch_start(trainer, model)
    assert all(torch.equal(_floats(model)[k], live[k]) for k in live)
    callback.on_test_epoch_end(trainer, model)

    callback.on_validation_epoch_start(trainer, model)
    callback.on_exception(trainer, model, RuntimeError("validation failed"))
    assert all(torch.equal(_floats(model)[k], live[k]) for k in live)
    assert callback._live_backup is None


@pytest.mark.parametrize(
    ("evaluate_with", "applied"), [("averaged", True), ("live", False)]
)
def test_train_end_leaves_the_evaluated_weights(
    evaluate_with: str, applied: bool
) -> None:
    model = _model()
    callback = EMAWeightAveragingCallback(
        _config(decay=0.5, decay_warmup_tau=0.0, evaluate_with=evaluate_with)
    )
    trainer = _start(callback, model)
    _optimizer_step(callback, trainer, model)
    _optimizer_step(callback, trainer, model)
    live = _floats(model)
    callback.on_train_end(trainer, model)
    target = callback.averaged if applied else live
    assert all(torch.equal(_floats(model)[k], target[k]) for k in target)


def test_test_pass_runs_on_the_average_and_restores_the_live_weights() -> None:
    model = _model()
    callback = EMAWeightAveragingCallback(_config(decay=0.5, decay_warmup_tau=0.0))
    trainer = _start(callback, model)
    _optimizer_step(callback, trainer, model)
    _optimizer_step(callback, trainer, model)
    live = _floats(model)
    callback.on_test_epoch_start(trainer, model)
    assert all(
        torch.equal(_floats(model)[k], callback.averaged[k]) for k in callback.averaged
    )
    callback.on_test_epoch_end(trainer, model)
    assert all(torch.equal(_floats(model)[k], live[k]) for k in live)
    assert callback._live_backup is None


def test_runtime_callbacks_add_no_averaging_for_a_schema_without_the_field() -> None:
    """cuvis-ai-schemas releases before the field have no
    CallbacksConfig.ema_weight_averaging. Core reads it through getattr, so such a
    config builds the usual runtime callbacks and no averaging callback."""
    config = SimpleNamespace(
        release_cuda_cache_on_validation=False,
        callbacks=SimpleNamespace(
            checkpoint=None, early_stopping=[], learning_rate_monitor=None
        ),
    )
    callbacks = build_runtime_callbacks(config)
    assert not [c for c in callbacks if isinstance(c, EMAWeightAveragingCallback)]
    assert any(isinstance(c, PostFitCallback) for c in callbacks)


def test_checkpoint_state_round_trip_resumes_the_average() -> None:
    model = _model()
    callback = EMAWeightAveragingCallback(_config(decay=0.5, decay_warmup_tau=0.0))
    trainer = _start(callback, model)
    _optimizer_step(callback, trainer, model)
    _optimizer_step(callback, trainer, model)
    state = callback.state_dict()
    assert (
        state["evaluate_with"] == "averaged"
        and state["updates"] == 2
        and state["last_step"] == 2
        and state["pending_epoch_update"] is False
    )
    assert all(v.device.type == "cpu" for v in state["averaged"].values())
    resumed = EMAWeightAveragingCallback(_config(decay=0.5, decay_warmup_tau=0.0))
    resumed.load_state_dict(state)
    resumed.on_fit_start(
        SimpleNamespace(global_step=2, current_epoch=0), copy.deepcopy(model)
    )
    assert resumed.updates == 2 and resumed._last_step == 2
    assert all(
        torch.equal(resumed.averaged[k], callback.averaged[k])
        for k in callback.averaged
    )
    assert callback.state_key == WEIGHT_AVERAGING_STATE_KEY


def test_resume_warns_when_the_module_lacks_an_averaged_tensor() -> None:
    """A checkpoint's average can name a tensor the resuming module no longer has
    (the pipeline changed between the run that wrote it and this one); dropping it
    silently is the one case ``copy_into``'s callers all warn on, so this should too."""
    from loguru import logger

    model = _model()
    callback = EMAWeightAveragingCallback(_config(decay=0.5, decay_warmup_tau=0.0))
    trainer = _start(callback, model)
    _optimizer_step(callback, trainer, model)
    state = callback.state_dict()
    state["averaged"]["ghost_param"] = torch.zeros(1)

    resumed = EMAWeightAveragingCallback(_config(decay=0.5, decay_warmup_tau=0.0))
    resumed.load_state_dict(state)
    messages: list[str] = []
    handle = logger.add(lambda m: messages.append(m.record["message"]), level="WARNING")
    try:
        resumed.on_fit_start(
            SimpleNamespace(global_step=1, current_epoch=0), copy.deepcopy(model)
        )
    finally:
        logger.remove(handle)

    assert "ghost_param" not in resumed.averaged
    assert len(messages) == 1 and "ghost_param" in messages[0]


def test_resume_starts_the_average_of_tensors_the_checkpoint_did_not_cover() -> None:
    """A parameter made trainable after the checkpoint was written has no saved
    average. It starts from its live value, as on a fresh fit, takes part in later
    updates and swaps, and the gap is logged rather than left silent."""
    from loguru import logger

    model = _model()
    model[0].bias.requires_grad_(False)
    callback = EMAWeightAveragingCallback(_config(decay=0.5, decay_warmup_tau=0.0))
    trainer = _start(callback, model)
    _optimizer_step(callback, trainer, model)
    state = callback.state_dict()
    assert "0.bias" not in state["averaged"]

    resumed_model = copy.deepcopy(model)
    resumed_model[0].bias.requires_grad_(True)
    resumed = EMAWeightAveragingCallback(_config(decay=0.5, decay_warmup_tau=0.0))
    resumed.load_state_dict(state)
    messages: list[str] = []
    handle = logger.add(lambda m: messages.append(m.record["message"]), level="WARNING")
    try:
        resume_trainer = SimpleNamespace(global_step=1, current_epoch=0)
        resumed.on_fit_start(resume_trainer, resumed_model)
    finally:
        logger.remove(handle)

    assert torch.equal(resumed.averaged["0.bias"], resumed_model[0].bias.detach())
    assert len(messages) == 1 and "0.bias" in messages[0]
    _optimizer_step(resumed, resume_trainer, resumed_model)
    assert resumed.updates == state["updates"] + 1


def test_exception_during_validation_puts_the_live_weights_back() -> None:
    """Lightning skips on_validation_epoch_end when a validation batch raises (an
    out-of-memory error, a failing metric node). The gRPC service keeps the pipeline
    for the session's next calls, so on_exception has to undo the swap."""
    model = _model()
    callback = EMAWeightAveragingCallback(_config(decay=0.5, decay_warmup_tau=0.0))
    trainer = _start(callback, model)
    _optimizer_step(callback, trainer, model)
    _optimizer_step(callback, trainer, model)
    live = _floats(model)
    callback.on_validation_epoch_start(trainer, model)
    assert not all(torch.equal(_floats(model)[k], live[k]) for k in live)

    callback.on_exception(trainer, model, RuntimeError("CUDA out of memory"))

    assert all(torch.equal(_floats(model)[k], live[k]) for k in live)
    assert callback._live_backup is None


def test_resumed_state_is_applied_to_a_standalone_validation_run() -> None:
    """restore-trainrun --checkpoint-path runs trainer.validate/test(ckpt_path=...),
    which never calls on_fit_start; the resumed average has to reach the module
    through on_validation_start / on_test_start too, or those runs score the
    live weights instead of the restored average. A pending epoch update is never
    drained by a standalone evaluation run."""
    from pytorch_lightning.trainer.states import TrainerFn

    model = _model()
    callback = EMAWeightAveragingCallback(_config(decay=0.5, decay_warmup_tau=0.0))
    trainer = _start(callback, model)
    _optimizer_step(callback, trainer, model)
    _optimizer_step(callback, trainer, model)
    state = callback.state_dict()

    resumed = EMAWeightAveragingCallback(_config(decay=0.5, decay_warmup_tau=0.0))
    resumed.load_state_dict(state)
    validate_trainer = SimpleNamespace(
        global_step=0, current_epoch=0, state=SimpleNamespace(fn=TrainerFn.VALIDATING)
    )
    fresh_model = copy.deepcopy(model)
    live = _floats(fresh_model)
    resumed.on_validation_start(validate_trainer, fresh_model)
    assert resumed.updates == 2
    resumed.on_validation_epoch_start(validate_trainer, fresh_model)
    assert all(
        torch.equal(_floats(fresh_model)[k], callback.averaged[k])
        for k in callback.averaged
    )
    resumed.on_validation_epoch_end(validate_trainer, fresh_model)
    assert all(torch.equal(_floats(fresh_model)[k], live[k]) for k in live)

    resumed_for_test = EMAWeightAveragingCallback(
        _config(decay=0.5, decay_warmup_tau=0.0)
    )
    resumed_for_test.load_state_dict(state)
    test_trainer = SimpleNamespace(
        global_step=0, current_epoch=0, state=SimpleNamespace(fn=TrainerFn.TESTING)
    )
    fresh_model_2 = copy.deepcopy(model)
    resumed_for_test.on_test_start(test_trainer, fresh_model_2)
    assert resumed_for_test.updates == 2
    resumed_for_test.on_test_epoch_start(test_trainer, fresh_model_2)
    assert all(
        torch.equal(_floats(fresh_model_2)[k], callback.averaged[k])
        for k in callback.averaged
    )


@pytest.mark.parametrize("stage", ["validate", "test"])
def test_resumed_pending_update_is_not_drained_by_a_standalone_evaluation_run(
    stage: str,
) -> None:
    """A standalone validate()/test() must leave a resumed pending mark untouched; only
    fit's on_train_epoch_start or on_train_end may consume it."""
    from pytorch_lightning.trainer.states import TrainerFn

    model = _model()
    callback = EMAWeightAveragingCallback(
        _config(
            decay=0.5,
            decay_warmup_tau=0.0,
            update_every_n_steps=0,
            update_starting_at_epoch=0,
        )
    )
    trainer = _start(callback, model)
    _train_step(model)
    trainer.current_epoch = 0
    callback.on_train_epoch_end(trainer, model)
    state = callback.state_dict()
    assert state["pending_epoch_update"] is True

    resumed = EMAWeightAveragingCallback(
        _config(
            decay=0.5,
            decay_warmup_tau=0.0,
            update_every_n_steps=0,
            update_starting_at_epoch=0,
        )
    )
    resumed.load_state_dict(state)
    if stage == "validate":
        fn = TrainerFn.VALIDATING
        hooks = (
            resumed.on_validation_start,
            resumed.on_validation_epoch_start,
            resumed.on_validation_epoch_end,
        )
    else:
        fn = TrainerFn.TESTING
        hooks = (
            resumed.on_test_start,
            resumed.on_test_epoch_start,
            resumed.on_test_epoch_end,
        )
    eval_trainer = SimpleNamespace(
        global_step=0, current_epoch=1, state=SimpleNamespace(fn=fn)
    )
    evaluated = copy.deepcopy(model)
    start, epoch_start, epoch_end = hooks
    start(eval_trainer, evaluated)
    updates_after_start = resumed.updates
    epoch_start(eval_trainer, evaluated)
    epoch_end(eval_trainer, evaluated)
    assert resumed.updates == updates_after_start
    assert resumed._pending_epoch_update is True


@needs_weight_averaging_schema
def test_runtime_callbacks_add_the_average_before_the_post_fit_step() -> None:
    from cuvis_ai_schemas.training import TrainingConfig
    from cuvis_ai_schemas.training.callbacks import (
        CallbacksConfig,
        EMAWeightAveragingConfig,
    )

    with_averaging = build_runtime_callbacks(
        TrainingConfig(
            callbacks=CallbacksConfig(ema_weight_averaging=EMAWeightAveragingConfig())
        )
    )
    kinds = [type(c) for c in with_averaging]
    assert EMAWeightAveragingCallback in kinds
    assert kinds.index(EMAWeightAveragingCallback) < kinds.index(PostFitCallback)
    assert EMAWeightAveragingCallback not in [
        type(c) for c in build_runtime_callbacks(TrainingConfig())
    ]


@needs_weight_averaging_schema
def test_runtime_callbacks_build_exactly_one_averaging_callback_when_set() -> None:
    """schemas' create_callbacks_from_config builds the other CallbacksConfig keys;
    core builds only this one. Two builders must never both add it."""
    from cuvis_ai_schemas.training import TrainingConfig
    from cuvis_ai_schemas.training.callbacks import (
        CallbacksConfig,
        EMAWeightAveragingConfig,
        create_callbacks_from_config,
    )

    config = CallbacksConfig(ema_weight_averaging=EMAWeightAveragingConfig())
    from_schemas = create_callbacks_from_config(config)
    assert EMAWeightAveragingCallback not in [type(c) for c in from_schemas]

    from_runtime = build_runtime_callbacks(TrainingConfig(callbacks=config))
    averaging_callbacks = [
        c for c in from_runtime if isinstance(c, EMAWeightAveragingCallback)
    ]
    assert len(averaging_callbacks) == 1

    unset = build_runtime_callbacks(TrainingConfig())
    assert not [c for c in unset if isinstance(c, EMAWeightAveragingCallback)]


class _Mean(Node):
    """Learns the mean of the data: loss = mean((data - w)^2)."""

    INPUT_SPECS = {"data": PortSpec(dtype=torch.float32, shape=(-1, -1))}
    OUTPUT_SPECS = {"out": PortSpec(dtype=torch.float32, shape=())}

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.weight = torch.nn.Parameter(torch.zeros(()))

    def forward(self, data, **_):
        return {"out": ((data - self.weight) ** 2).mean()}


class _Loss(Node):
    INPUT_SPECS = {"value": PortSpec(dtype=torch.float32, shape=())}
    OUTPUT_SPECS = {"loss": PortSpec(dtype=torch.float32, shape=())}
    EXECUTION_STAGES = {ExecutionStage.TRAIN, ExecutionStage.VAL, ExecutionStage.TEST}

    def forward(self, value, **_):
        return {"loss": value}


class _Data(pl.LightningDataModule):
    def _loader(self, seed: int):
        generator = torch.Generator().manual_seed(seed)
        items = [torch.randn(4, generator=generator) + 3.0 for _ in range(8)]
        return DataLoader(
            items, batch_size=2, collate_fn=lambda b: {"data": torch.stack(b)}
        )

    def train_dataloader(self):
        return self._loader(0)

    def val_dataloader(self):
        return self._loader(1)

    def test_dataloader(self):
        return self._loader(2)


@needs_weight_averaging_schema
def test_fit_saves_the_average_of_the_best_checkpoint(tmp_path) -> None:
    from cuvis_ai_core.training.config import (
        CallbacksConfig,
        ModelCheckpointConfig,
        OptimizerConfig,
        TrainingConfig,
    )
    from cuvis_ai_core.training.trainers import GradientTrainer
    from cuvis_ai_schemas.training.callbacks import EMAWeightAveragingConfig

    pipeline = CuvisPipeline("ema_fit")
    node, loss = _Mean(name="mean"), _Loss(name="loss")
    pipeline.connect(node.outputs.out, loss.value)
    trainer = GradientTrainer(
        pipeline=pipeline,
        datamodule=_Data(),
        loss_nodes=[loss],
        training_config=TrainingConfig(
            seed=0,
            max_epochs=3,
            accelerator="cpu",
            enable_progress_bar=False,
            num_sanity_val_steps=0,
            default_root_dir=str(tmp_path),
            optimizer=OptimizerConfig(name="sgd", lr=0.3),
            callbacks=CallbacksConfig(
                ema_weight_averaging=EMAWeightAveragingConfig(
                    decay=0.5, update_starting_at_epoch=0
                ),
                checkpoint=ModelCheckpointConfig(
                    dirpath=str(tmp_path / "checkpoints"),
                    monitor="val_loss",
                    mode="min",
                    save_top_k=1,
                ),
            ),
        ),
    )
    trainer.fit()
    callback = next(
        c
        for c in trainer.trainer.callbacks
        if isinstance(c, EMAWeightAveragingCallback)
    )
    best = torch.load(
        trainer.trainer.checkpoint_callback.best_model_path, weights_only=True
    )
    saved = best["callbacks"][WEIGHT_AVERAGING_STATE_KEY]
    assert saved["evaluate_with"] == "averaged" and saved["updates"] > 0
    name = next(k for k in saved["averaged"] if k.endswith("weight"))
    # the pipeline holds the best checkpoint's average, not its live weights
    assert torch.allclose(node.weight.detach().cpu(), saved["averaged"][name])
    live = best["state_dict"][name]
    assert not torch.allclose(saved["averaged"][name], live)
    assert callback.updates > 0


@needs_weight_averaging_schema
def test_standalone_validate_and_test_use_the_saved_average(tmp_path) -> None:
    """A standalone validate()/test() call on a restored checkpoint must see the saved
    average on the pipeline, never a pending update it never runs a training epoch to
    drain."""
    from cuvis_ai_core.training.config import (
        CallbacksConfig,
        ModelCheckpointConfig,
        OptimizerConfig,
        TrainingConfig,
    )
    from cuvis_ai_core.training.trainers import GradientTrainer
    from cuvis_ai_schemas.training.callbacks import EMAWeightAveragingConfig

    pipeline = CuvisPipeline("ema_standalone")
    node, loss = _Mean(name="mean"), _Loss(name="loss")
    pipeline.connect(node.outputs.out, loss.value)
    training_config = TrainingConfig(
        seed=0,
        max_epochs=2,
        accelerator="cpu",
        enable_progress_bar=False,
        num_sanity_val_steps=0,
        default_root_dir=str(tmp_path),
        optimizer=OptimizerConfig(name="sgd", lr=0.3),
        callbacks=CallbacksConfig(
            ema_weight_averaging=EMAWeightAveragingConfig(decay=0.5),
            checkpoint=ModelCheckpointConfig(
                dirpath=str(tmp_path / "checkpoints"),
                monitor="val_loss",
                mode="min",
                save_top_k=1,
            ),
        ),
    )
    fit_trainer = GradientTrainer(
        pipeline=pipeline,
        datamodule=_Data(),
        loss_nodes=[loss],
        training_config=training_config,
    )
    fit_trainer.fit()
    best = torch.load(
        fit_trainer.trainer.checkpoint_callback.best_model_path, weights_only=True
    )
    saved = best["callbacks"][WEIGHT_AVERAGING_STATE_KEY]
    weight_name = next(k for k in saved["averaged"] if k.endswith("weight"))
    saved_average = float(saved["averaged"][weight_name])

    second_pipeline = CuvisPipeline("ema_standalone_2")
    second_node, second_loss = _Mean(name="mean"), _Loss(name="loss")
    second_pipeline.connect(second_node.outputs.out, second_loss.value)
    second_trainer = GradientTrainer(
        pipeline=second_pipeline,
        datamodule=_Data(),
        loss_nodes=[second_loss],
        training_config=training_config,
    )
    # A fresh callback loaded from the best checkpoint's saved state stands in for
    # the restored checkpoint a standalone validate()/test() call would load.
    averaging_callback = EMAWeightAveragingCallback(
        training_config.callbacks.ema_weight_averaging
    )
    averaging_callback.load_state_dict(saved)
    validate_trainer = SimpleNamespace(global_step=0, current_epoch=0)
    live_before = float(second_node.weight)
    from pytorch_lightning.trainer.states import TrainerFn

    averaging_callback.on_validation_start(
        SimpleNamespace(
            global_step=0,
            current_epoch=0,
            state=SimpleNamespace(fn=TrainerFn.VALIDATING),
        ),
        second_trainer,
    )
    averaging_callback.on_validation_epoch_start(validate_trainer, second_trainer)
    assert math.isclose(float(second_node.weight), saved_average, abs_tol=1e-6)
    averaging_callback.on_validation_epoch_end(validate_trainer, second_trainer)
    assert float(second_node.weight) == live_before


class _FailSecondValidation(pl.Callback):
    """Records the live weight at the end of every training batch and raises in the
    second epoch's validation, after the average has moved away from the live weights."""

    def __init__(self, node: _Mean) -> None:
        self.node = node
        self.live_before_validation: float | None = None

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.live_before_validation = float(self.node.weight.detach())

    def on_validation_batch_start(
        self, trainer, pl_module, batch, batch_idx, dataloader_idx=0
    ):
        if trainer.current_epoch == 1:
            raise RuntimeError("validation failed")


@needs_weight_averaging_schema
def test_a_fit_that_fails_in_validation_leaves_the_live_weights(tmp_path) -> None:
    """A real fit whose validation raises: the pipeline the caller keeps (a gRPC
    session's, until CloseSession) must hold the live weights, not the average."""
    from cuvis_ai_core.training.config import OptimizerConfig, TrainingConfig
    from cuvis_ai_core.training.trainers import GradientTrainer
    from cuvis_ai_schemas.training.callbacks import (
        CallbacksConfig,
        EMAWeightAveragingConfig,
    )

    pipeline = CuvisPipeline("ema_failure")
    node, loss = _Mean(name="mean"), _Loss(name="loss")
    pipeline.connect(node.outputs.out, loss.value)
    failing = _FailSecondValidation(node)
    trainer = GradientTrainer(
        pipeline=pipeline,
        datamodule=_Data(),
        loss_nodes=[loss],
        training_config=TrainingConfig(
            seed=0,
            max_epochs=3,
            accelerator="cpu",
            enable_progress_bar=False,
            num_sanity_val_steps=0,
            default_root_dir=str(tmp_path),
            optimizer=OptimizerConfig(name="sgd", lr=0.3),
            callbacks=CallbacksConfig(
                ema_weight_averaging=EMAWeightAveragingConfig(decay=0.5)
            ),
        ),
        callbacks=[failing],
    )
    with pytest.raises(RuntimeError, match="validation failed"):
        trainer.fit()
    averaging_callback = next(
        c
        for c in trainer.trainer.callbacks
        if isinstance(c, EMAWeightAveragingCallback)
    )
    weight_name = next(k for k in averaging_callback.averaged if k.endswith("weight"))
    average = float(averaging_callback.averaged[weight_name])
    assert failing.live_before_validation is not None
    assert not math.isclose(average, failing.live_before_validation, abs_tol=1e-6)
    assert math.isclose(
        float(node.weight.detach()), failing.live_before_validation, abs_tol=1e-7
    )


@needs_weight_averaging_schema
def test_an_exception_checkpoint_keeps_the_average_to_resume(tmp_path) -> None:
    """Lightning runs checkpoint callbacks last, so OnExceptionCheckpoint saves after
    the averaging callback has handled the failure; the checkpoint must still hold the
    average and its update count, or a resumed run restarts the average."""
    from pytorch_lightning.callbacks import OnExceptionCheckpoint

    from cuvis_ai_core.training.config import (
        ModelCheckpointConfig,
        OptimizerConfig,
        TrainingConfig,
    )
    from cuvis_ai_core.training.trainers import GradientTrainer
    from cuvis_ai_schemas.training.callbacks import (
        CallbacksConfig,
        EMAWeightAveragingConfig,
    )

    pipeline = CuvisPipeline("ema_exception_checkpoint")
    node, loss = _Mean(name="mean"), _Loss(name="loss")
    pipeline.connect(node.outputs.out, loss.value)
    trainer = GradientTrainer(
        pipeline=pipeline,
        datamodule=_Data(),
        loss_nodes=[loss],
        training_config=TrainingConfig(
            seed=0,
            max_epochs=3,
            accelerator="cpu",
            enable_progress_bar=False,
            num_sanity_val_steps=0,
            default_root_dir=str(tmp_path),
            optimizer=OptimizerConfig(name="sgd", lr=0.3),
            callbacks=CallbacksConfig(
                ema_weight_averaging=EMAWeightAveragingConfig(decay=0.5),
                checkpoint=ModelCheckpointConfig(
                    dirpath=str(tmp_path / "checkpoints"),
                    monitor="val_loss",
                    mode="min",
                    save_top_k=1,
                ),
            ),
        ),
        callbacks=[
            _FailSecondValidation(node),
            OnExceptionCheckpoint(dirpath=str(tmp_path)),
        ],
    )
    with pytest.raises(RuntimeError, match="validation failed"):
        trainer.fit()
    averaging_callback = next(
        c
        for c in trainer.trainer.callbacks
        if isinstance(c, EMAWeightAveragingCallback)
    )

    saved = torch.load(tmp_path / "on_exception.ckpt", weights_only=True)
    state = saved["callbacks"][WEIGHT_AVERAGING_STATE_KEY]
    assert state["updates"] == averaging_callback.updates > 0
    name = next(k for k in state["averaged"] if k.endswith("weight"))
    assert torch.equal(state["averaged"][name], averaging_callback.averaged[name])


@needs_weight_averaging_schema
@pytest.mark.parametrize("early_stop", [False, True], ids=["last_epoch", "early_stop"])
def test_last_epoch_and_early_stop_flush_before_post_fit_callback(
    tmp_path, early_stop: bool
) -> None:
    """The epoch-end update of the last epoch has no next epoch start, whether
    max_epochs or EarlyStopping ended the run; on_train_end applies it, so the module
    the post-fit step reads carries the final average.

    Epoch-end updates only: epoch 0's update lands at epoch 1's start, epoch 1's at
    train end, so two updates in both cases. With mode "max" and patience 1 the stop
    comes at epoch 1, whose validation scores the average (a copy of epoch 0's
    weights) and so cannot improve on epoch 0."""
    from cuvis_ai_core.training.config import OptimizerConfig, TrainingConfig
    from cuvis_ai_core.training.trainers import GradientTrainer
    from cuvis_ai_schemas.training.callbacks import (
        CallbacksConfig,
        EarlyStoppingConfig,
        EMAWeightAveragingConfig,
    )

    pipeline = CuvisPipeline("ema_flush")
    node, loss = _Mean(name="mean"), _Loss(name="loss")
    pipeline.connect(node.outputs.out, loss.value)
    early_stopping = (
        [EarlyStoppingConfig(monitor="val_loss", mode="max", patience=1)]
        if early_stop
        else []
    )
    trainer = GradientTrainer(
        pipeline=pipeline,
        datamodule=_Data(),
        loss_nodes=[loss],
        training_config=TrainingConfig(
            seed=0,
            max_epochs=5 if early_stop else 2,
            accelerator="cpu",
            enable_progress_bar=False,
            num_sanity_val_steps=0,
            default_root_dir=str(tmp_path),
            optimizer=OptimizerConfig(name="sgd", lr=0.3),
            callbacks=CallbacksConfig(
                ema_weight_averaging=EMAWeightAveragingConfig(
                    decay=0.5,
                    update_every_n_steps=0,
                    update_starting_at_epoch=0,
                ),
                early_stopping=early_stopping,
            ),
        ),
    )
    trainer.fit()
    averaging_callback = next(
        c
        for c in trainer.trainer.callbacks
        if isinstance(c, EMAWeightAveragingCallback)
    )
    assert trainer.trainer.current_epoch == 2
    assert trainer.trainer.should_stop is early_stop
    assert averaging_callback.updates == 2
    assert averaging_callback._pending_epoch_update is False
    weight_name = next(k for k in averaging_callback.averaged if k.endswith("weight"))
    assert torch.equal(
        node.weight.detach().cpu(), averaging_callback.averaged[weight_name].cpu()
    )


class _ValidationRecorder(pl.Callback):
    """Records the weight the module carries in each epoch's validation pass."""

    def __init__(self, node: _Mean) -> None:
        self.node = node
        self.seen: dict[int, float] = {}

    def on_validation_batch_start(
        self, trainer, pl_module, batch, batch_idx, dataloader_idx=0
    ):
        if batch_idx == 0 and not trainer.sanity_checking:
            self.seen[int(trainer.current_epoch)] = float(self.node.weight.detach())


@needs_weight_averaging_schema
def test_each_epoch_checkpoint_holds_the_average_validation_scored(tmp_path) -> None:
    """Lightning's own hook order: validation runs inside the training epoch, then
    on_train_epoch_end, then ModelCheckpoint's epoch-end save (checkpoint callbacks
    run last). With the epoch-end update deferred, every checkpoint holds the average
    its validation pass scored, with the update still pending."""
    from cuvis_ai_core.training.config import (
        CallbacksConfig,
        ModelCheckpointConfig,
        OptimizerConfig,
        TrainingConfig,
    )
    from cuvis_ai_core.training.trainers import GradientTrainer
    from cuvis_ai_schemas.training.callbacks import (
        EMAWeightAveragingConfig,
        create_callbacks_from_config,
    )

    pipeline = CuvisPipeline("ema_epoch_checkpoints")
    node, loss = _Mean(name="mean"), _Loss(name="loss")
    pipeline.connect(node.outputs.out, loss.value)
    recorder = _ValidationRecorder(node)
    training_config = TrainingConfig(
        seed=0,
        max_epochs=3,
        accelerator="cpu",
        enable_progress_bar=False,
        num_sanity_val_steps=0,
        default_root_dir=str(tmp_path),
        optimizer=OptimizerConfig(name="sgd", lr=0.3),
        callbacks=CallbacksConfig(
            ema_weight_averaging=EMAWeightAveragingConfig(
                decay=0.5, update_starting_at_epoch=0
            ),
            checkpoint=ModelCheckpointConfig(
                dirpath=str(tmp_path / "checkpoints"),
                monitor="val_loss",
                mode="min",
                save_top_k=-1,
                filename="epoch{epoch}",
            ),
        ),
    )
    # Explicit callbacks replace the config-built ones, so the config's
    # ModelCheckpoint goes in next to the recorder.
    trainer = GradientTrainer(
        pipeline=pipeline,
        datamodule=_Data(),
        loss_nodes=[loss],
        training_config=training_config,
        callbacks=[*create_callbacks_from_config(training_config.callbacks), recorder],
    )
    trainer.fit()

    checkpoints = sorted((tmp_path / "checkpoints").glob("*.ckpt"))
    assert len(checkpoints) == 3
    for path in checkpoints:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        state = saved["callbacks"][WEIGHT_AVERAGING_STATE_KEY]
        name = next(k for k in state["averaged"] if k.endswith("weight"))
        assert state["pending_epoch_update"] is True, path.name
        assert float(state["averaged"][name]) == recorder.seen[int(saved["epoch"])], (
            path.name
        )


@needs_weight_averaging_schema
def test_validate_from_a_checkpoint_scores_its_saved_average(tmp_path) -> None:
    """restore-trainrun's evaluation path: a fresh trainer runs
    validate(ckpt_path=...) on a saved checkpoint. Lightning restores the callback
    state without on_fit_start, so validation must still score the saved average,
    the checkpoint's live weights must be back on the pipeline afterwards, and the
    saved pending epoch update must stay pending."""
    from cuvis_ai_core.training.config import (
        CallbacksConfig,
        ModelCheckpointConfig,
        OptimizerConfig,
        TrainingConfig,
    )
    from cuvis_ai_core.training.trainers import GradientTrainer
    from cuvis_ai_schemas.training.callbacks import EMAWeightAveragingConfig

    training_config = TrainingConfig(
        seed=0,
        max_epochs=3,
        accelerator="cpu",
        enable_progress_bar=False,
        num_sanity_val_steps=0,
        default_root_dir=str(tmp_path),
        optimizer=OptimizerConfig(name="sgd", lr=0.3),
        callbacks=CallbacksConfig(
            ema_weight_averaging=EMAWeightAveragingConfig(
                decay=0.5, update_starting_at_epoch=0
            ),
            checkpoint=ModelCheckpointConfig(
                dirpath=str(tmp_path / "checkpoints"),
                monitor="val_loss",
                mode="min",
                save_top_k=1,
            ),
        ),
    )
    pipeline = CuvisPipeline("ema_validate_from_checkpoint")
    node, loss = _Mean(name="mean"), _Loss(name="loss")
    pipeline.connect(node.outputs.out, loss.value)
    fit_trainer = GradientTrainer(
        pipeline=pipeline,
        datamodule=_Data(),
        loss_nodes=[loss],
        training_config=training_config,
    )
    fit_trainer.fit()
    best_path = fit_trainer.trainer.checkpoint_callback.best_model_path
    best = torch.load(best_path, map_location="cpu", weights_only=True)
    state = best["callbacks"][WEIGHT_AVERAGING_STATE_KEY]
    name = next(k for k in state["averaged"] if k.endswith("weight"))
    assert state["pending_epoch_update"] is True
    assert float(state["averaged"][name]) != float(best["state_dict"][name])

    second_pipeline = CuvisPipeline("ema_validate_from_checkpoint_2")
    second_node, second_loss = _Mean(name="mean"), _Loss(name="loss")
    second_pipeline.connect(second_node.outputs.out, second_loss.value)
    recorder = _ValidationRecorder(second_node)
    second_trainer = GradientTrainer(
        pipeline=second_pipeline,
        datamodule=_Data(),
        loss_nodes=[second_loss],
        training_config=training_config,
        callbacks=[recorder],
    )
    second_trainer.validate(ckpt_path=str(best_path))

    averaging_callback = next(
        c
        for c in second_trainer.trainer.callbacks
        if isinstance(c, EMAWeightAveragingCallback)
    )
    assert list(recorder.seen.values()) == [float(state["averaged"][name])]
    assert float(second_node.weight.detach()) == float(best["state_dict"][name])
    assert averaging_callback._pending_epoch_update is True


def test_a_parameter_frozen_during_the_fit_keeps_its_average() -> None:
    """Freezing a parameter mid-fit (Node.freeze) must not break the next update or
    swap, and its average is still applied at the end of training."""
    model = _model()
    callback = EMAWeightAveragingCallback(_config(decay=0.5, decay_warmup_tau=0.0))
    trainer = _start(callback, model)
    _optimizer_step(callback, trainer, model)
    model[0].weight.requires_grad_(False)

    _optimizer_step(callback, trainer, model)
    callback.on_validation_epoch_start(trainer, model)
    callback.on_validation_epoch_end(trainer, model)
    callback.on_train_end(trainer, model)

    assert callback.updates == 2
    assert torch.equal(model[0].weight.detach(), callback.averaged["0.weight"])


def test_resume_applies_the_average_of_parameters_frozen_at_restore() -> None:
    """A model rebuilt for evaluation can have its nodes frozen; a checkpoint's
    average of those parameters still has to be the one validate(ckpt_path=...)
    scores, not the live weights."""
    from pytorch_lightning.trainer.states import TrainerFn

    model = _model()
    callback = EMAWeightAveragingCallback(_config(decay=0.5, decay_warmup_tau=0.0))
    trainer = _start(callback, model)
    _optimizer_step(callback, trainer, model)
    _optimizer_step(callback, trainer, model)
    state = callback.state_dict()

    frozen = copy.deepcopy(model)
    frozen.requires_grad_(False)
    resumed = EMAWeightAveragingCallback(_config(decay=0.5, decay_warmup_tau=0.0))
    resumed.load_state_dict(state)
    validating = SimpleNamespace(
        global_step=2, current_epoch=0, state=SimpleNamespace(fn=TrainerFn.VALIDATING)
    )
    resumed.on_validation_start(validating, frozen)
    resumed.on_validation_epoch_start(validating, frozen)

    for name, value in state["averaged"].items():
        assert torch.equal(dict(frozen.named_parameters()).get(name, value), value)
    assert torch.equal(frozen[0].weight.detach(), state["averaged"]["0.weight"])


def test_resume_takes_the_dtype_of_the_live_weights() -> None:
    """A run resumed at another precision (a float32 checkpoint into a float64 or
    bfloat16 model) keeps averaging: the restored average takes the live dtype."""
    model = _model()
    callback = EMAWeightAveragingCallback(_config(decay=0.5, decay_warmup_tau=0.0))
    trainer = _start(callback, model)
    _optimizer_step(callback, trainer, model)
    state = callback.state_dict()

    wider = copy.deepcopy(model).double()
    resumed = EMAWeightAveragingCallback(_config(decay=0.5, decay_warmup_tau=0.0))
    resumed.load_state_dict(state)
    resumed_trainer = SimpleNamespace(global_step=1, current_epoch=0)
    resumed.on_fit_start(resumed_trainer, wider)
    _optimizer_step(resumed, resumed_trainer, wider)

    assert resumed.updates == 2
    assert all(v.dtype == torch.float64 for v in resumed.averaged.values())


class _EvaluationRecorder(pl.Callback):
    """Records the weight the module carries in a standalone validate() pass."""

    def __init__(self, node: _Mean) -> None:
        self.node = node
        self.seen: list[float] = []

    def on_validation_batch_start(
        self, trainer, pl_module, batch, batch_idx, dataloader_idx=0
    ):
        from pytorch_lightning.trainer.states import TrainerFn

        if batch_idx == 0 and trainer.state.fn == TrainerFn.VALIDATING:
            self.seen.append(float(self.node.weight.detach()))


@needs_weight_averaging_schema
def test_validate_after_fit_scores_the_restored_pipeline(tmp_path) -> None:
    """validate() with no ckpt_path after a fit scores the module as the post-fit step
    left it (the best checkpoint's average), not the callback's last in-memory one."""
    from cuvis_ai_core.training.config import (
        CallbacksConfig,
        ModelCheckpointConfig,
        OptimizerConfig,
        TrainingConfig,
    )
    from cuvis_ai_core.training.trainers import GradientTrainer
    from cuvis_ai_schemas.training.callbacks import EMAWeightAveragingConfig

    pipeline = CuvisPipeline("ema_validate_after_fit")
    node, loss = _Mean(name="mean"), _Loss(name="loss")
    pipeline.connect(node.outputs.out, loss.value)
    recorder = _EvaluationRecorder(node)
    trainer = GradientTrainer(
        pipeline=pipeline,
        datamodule=_Data(),
        loss_nodes=[loss],
        training_config=TrainingConfig(
            seed=0,
            max_epochs=3,
            accelerator="cpu",
            enable_progress_bar=False,
            num_sanity_val_steps=0,
            default_root_dir=str(tmp_path),
            optimizer=OptimizerConfig(name="sgd", lr=0.3),
            callbacks=CallbacksConfig(
                ema_weight_averaging=EMAWeightAveragingConfig(
                    decay=0.5, update_starting_at_epoch=0
                ),
                checkpoint=ModelCheckpointConfig(
                    dirpath=str(tmp_path / "checkpoints"),
                    monitor="val_loss",
                    mode="min",
                    save_top_k=1,
                ),
            ),
        ),
        callbacks=[recorder],
    )
    trainer.fit()
    after_fit = float(node.weight.detach())

    trainer.validate()

    assert recorder.seen == [pytest.approx(after_fit)]
    assert float(node.weight.detach()) == pytest.approx(after_fit)


@needs_weight_averaging_schema
def test_a_checkpoint_saved_after_the_fit_is_scored_on_its_own_weights(
    tmp_path,
) -> None:
    """A checkpoint saved by hand after the fit holds the module as the post-fit step
    left it and no average, so validate(ckpt_path=...) scores those weights instead of
    swapping the callback's last training average over them."""
    from cuvis_ai_core.training.config import (
        CallbacksConfig,
        ModelCheckpointConfig,
        OptimizerConfig,
        TrainingConfig,
    )
    from cuvis_ai_core.training.trainers import GradientTrainer
    from cuvis_ai_schemas.training.callbacks import EMAWeightAveragingConfig

    pipeline = CuvisPipeline("ema_checkpoint_after_fit")
    node, loss = _Mean(name="mean"), _Loss(name="loss")
    pipeline.connect(node.outputs.out, loss.value)
    recorder = _EvaluationRecorder(node)
    trainer = GradientTrainer(
        pipeline=pipeline,
        datamodule=_Data(),
        loss_nodes=[loss],
        training_config=TrainingConfig(
            seed=0,
            max_epochs=3,
            accelerator="cpu",
            enable_progress_bar=False,
            num_sanity_val_steps=0,
            default_root_dir=str(tmp_path),
            optimizer=OptimizerConfig(name="sgd", lr=0.3),
            callbacks=CallbacksConfig(
                ema_weight_averaging=EMAWeightAveragingConfig(
                    decay=0.5, update_starting_at_epoch=0
                ),
                checkpoint=ModelCheckpointConfig(
                    dirpath=str(tmp_path / "checkpoints"),
                    monitor="val_loss",
                    mode="min",
                    save_top_k=1,
                ),
            ),
        ),
        callbacks=[recorder],
    )
    trainer.fit()
    with torch.no_grad():
        node.weight.fill_(7.0)  # what a post-fit calibration leaves on the module
    after_fit = tmp_path / "after_fit.ckpt"
    trainer.trainer.save_checkpoint(str(after_fit))

    saved = torch.load(after_fit, weights_only=True)
    assert WEIGHT_AVERAGING_STATE_KEY not in (saved.get("callbacks") or {})
    trainer.validate(ckpt_path=str(after_fit))

    assert recorder.seen == [pytest.approx(7.0)]


@needs_weight_averaging_schema
def test_a_last_checkpoint_written_at_train_end_holds_no_average(tmp_path) -> None:
    """With save_top_k=0 ModelCheckpoint writes save_last only in on_train_end, after
    the averaging callback put the average on the module and the post-fit step ran.
    The module no longer holds the live weights the average belongs to, so that
    checkpoint holds no average."""
    from cuvis_ai_core.training.config import (
        CallbacksConfig,
        ModelCheckpointConfig,
        OptimizerConfig,
        TrainingConfig,
    )
    from cuvis_ai_core.training.trainers import GradientTrainer
    from cuvis_ai_schemas.training.callbacks import EMAWeightAveragingConfig

    pipeline = CuvisPipeline("ema_last_at_train_end")
    node, loss = _Mean(name="mean"), _Loss(name="loss")
    pipeline.connect(node.outputs.out, loss.value)
    trainer = GradientTrainer(
        pipeline=pipeline,
        datamodule=_Data(),
        loss_nodes=[loss],
        training_config=TrainingConfig(
            seed=0,
            max_epochs=2,
            accelerator="cpu",
            enable_progress_bar=False,
            num_sanity_val_steps=0,
            default_root_dir=str(tmp_path),
            optimizer=OptimizerConfig(name="sgd", lr=0.3),
            callbacks=CallbacksConfig(
                ema_weight_averaging=EMAWeightAveragingConfig(decay=0.5),
                checkpoint=ModelCheckpointConfig(
                    dirpath=str(tmp_path / "checkpoints"),
                    monitor="val_loss",
                    mode="min",
                    save_top_k=0,
                    save_last=True,
                ),
            ),
        ),
    )
    trainer.fit()

    last = torch.load(tmp_path / "checkpoints" / "last.ckpt", weights_only=True)
    assert last["global_step"] == trainer.trainer.global_step
    assert WEIGHT_AVERAGING_STATE_KEY not in (last.get("callbacks") or {})


def test_after_a_fit_a_later_pass_and_checkpoint_carry_no_average() -> None:
    """Once the fit ends the callback stops swapping: a later validate() or test()
    on the same trainer scores the module as the post-fit step left it, and a
    checkpoint saved then holds no callback state. The average stays readable on the
    callback, off the training device."""
    from pytorch_lightning.trainer.states import TrainerFn

    model = _model()
    callback = EMAWeightAveragingCallback(_config(decay=0.5, decay_warmup_tau=0.0))
    trainer = _start(callback, model)
    _optimizer_step(callback, trainer, model)
    _optimizer_step(callback, trainer, model)
    callback.on_train_end(trainer, model)
    # a checkpoint ModelCheckpoint writes later in on_train_end (save_last) is
    # already past the applied average, before teardown runs
    assert callback.state_dict() == {}
    averaged = {k: v.clone() for k, v in callback.averaged.items()}
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(3.0)  # what a post-fit restore leaves on the module
    restored = _floats(model)

    callback.teardown(trainer, model, stage="fit")
    trainer.state = SimpleNamespace(fn=TrainerFn.TESTING)
    callback.on_test_epoch_start(trainer, model)

    assert callback._live_backup is None
    assert all(torch.equal(_floats(model)[k], restored[k]) for k in restored)
    assert callback.state_dict() == {}
    assert callback.updates == 2
    assert all(torch.equal(callback.averaged[k], averaged[k].cpu()) for k in averaged)
    assert all(v.device.type == "cpu" for v in callback.averaged.values())


def test_a_checkpoint_without_an_average_is_scored_on_its_own_weights() -> None:
    """validate(ckpt A) applies A's average; a later validate(ckpt B) whose checkpoint
    holds no average (an older or weights-only checkpoint, for which Lightning never
    calls load_state_dict) scores B's own weights, not A's average."""
    from pytorch_lightning.trainer.states import TrainerFn

    model = _model()
    fit_callback = EMAWeightAveragingCallback(_config(decay=0.5, decay_warmup_tau=0.0))
    trainer = _start(fit_callback, model)
    _optimizer_step(fit_callback, trainer, model)
    _optimizer_step(fit_callback, trainer, model)
    state_a = fit_callback.state_dict()

    callback = EMAWeightAveragingCallback(_config(decay=0.5, decay_warmup_tau=0.0))
    validating = SimpleNamespace(
        global_step=0, current_epoch=0, state=SimpleNamespace(fn=TrainerFn.VALIDATING)
    )
    module_a = copy.deepcopy(model)
    callback.load_state_dict(state_a)
    callback.on_validation_start(validating, module_a)
    callback.on_validation_epoch_start(validating, module_a)
    assert torch.equal(module_a[0].weight.detach(), state_a["averaged"]["0.weight"])
    callback.on_validation_epoch_end(validating, module_a)
    callback.teardown(validating, module_a, stage="validate")

    module_b = copy.deepcopy(model)
    with torch.no_grad():
        module_b[0].weight.fill_(99.0)
    callback.on_validation_start(validating, module_b)
    callback.on_validation_epoch_start(validating, module_b)

    assert bool((module_b[0].weight.detach() == 99.0).all())
    assert callback._live_backup is None
    # a checkpoint saved now holds B's weights, so it must not carry A's average
    assert callback.state_dict() == {}


def test_live_evaluation_keeps_the_average_in_checkpoints_after_the_fit() -> None:
    """With evaluate_with: live the average never reaches the module, so checkpoints
    written at the end of the fit or after it keep it, and a resumed run continues it."""
    live = _config(decay=0.5, decay_warmup_tau=0.0, evaluate_with="live")
    model = _model()
    callback = EMAWeightAveragingCallback(live)
    trainer = _start(callback, model)
    _optimizer_step(callback, trainer, model)
    _optimizer_step(callback, trainer, model)
    callback.on_train_end(trainer, model)
    at_train_end = callback.state_dict()
    callback.teardown(trainer, model, stage="fit")
    after_fit = callback.state_dict()

    assert at_train_end["updates"] == after_fit["updates"] == 2
    resumed = EMAWeightAveragingCallback(live)
    resumed.load_state_dict(after_fit)
    _start(resumed, copy.deepcopy(model))
    assert resumed.updates == 2


@pytest.mark.parametrize("ending", ["teardown", "on_exception"])
def test_an_average_loaded_for_a_run_that_never_started_is_dropped(ending) -> None:
    """validate(ckpt A) whose loop never starts (an empty loader, a failure before
    on_validation_start) leaves no average of A queued: a later validate() without a
    checkpoint scores the module as it is."""
    from pytorch_lightning.trainer.states import TrainerFn

    model = _model()
    fit_callback = EMAWeightAveragingCallback(_config(decay=0.5, decay_warmup_tau=0.0))
    trainer = _start(fit_callback, model)
    _optimizer_step(fit_callback, trainer, model)
    _optimizer_step(fit_callback, trainer, model)
    state_a = fit_callback.state_dict()

    callback = EMAWeightAveragingCallback(_config(decay=0.5, decay_warmup_tau=0.0))
    validating = SimpleNamespace(
        global_step=0, current_epoch=0, state=SimpleNamespace(fn=TrainerFn.VALIDATING)
    )
    module = copy.deepcopy(model)
    callback.load_state_dict(state_a)
    if ending == "teardown":
        callback.teardown(validating, module, stage="validate")
    else:
        callback.on_exception(validating, module, RuntimeError("setup failed"))
    with torch.no_grad():
        module[0].weight.fill_(99.0)
    callback.on_validation_start(validating, module)
    callback.on_validation_epoch_start(validating, module)

    assert bool((module[0].weight.detach() == 99.0).all())
    assert callback._live_backup is None


def test_a_failed_fit_stops_swapping_the_average_in() -> None:
    """Lightning never calls teardown after a failed fit; on_exception puts the live
    weights back and stops the callback from swapping its average into a later pass
    on the same trainer, and moves the average off the training device."""
    from pytorch_lightning.trainer.states import TrainerFn

    model = _model()
    callback = EMAWeightAveragingCallback(_config(decay=0.5, decay_warmup_tau=0.0))
    trainer = _start(callback, model)
    _optimizer_step(callback, trainer, model)
    callback.on_validation_epoch_start(trainer, model)
    callback.on_exception(trainer, model, RuntimeError("validation batch failed"))
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(42.0)
    current = _floats(model)

    trainer.state = SimpleNamespace(fn=TrainerFn.VALIDATING)
    callback.on_validation_start(trainer, model)
    callback.on_validation_epoch_start(trainer, model)

    assert callback._live_backup is None
    assert all(torch.equal(_floats(model)[k], current[k]) for k in current)
    assert callback.updates == 1
    assert all(v.device.type == "cpu" for v in callback.averaged.values())


def test_a_failed_fit_keeps_its_average_in_the_checkpoint_state() -> None:
    """After a failure the module holds the live weights the average belongs to, so
    the state an exception checkpoint saves resumes the average, its update count and
    a pending epoch-end update."""
    model = _model()
    callback = EMAWeightAveragingCallback(
        _config(decay=0.5, decay_warmup_tau=0.0, update_starting_at_epoch=0)
    )
    trainer = _start(callback, model)
    _optimizer_step(callback, trainer, model)
    _optimizer_step(callback, trainer, model)
    callback.on_train_epoch_end(trainer, model)
    averaged = {k: v.clone() for k, v in callback.averaged.items()}
    callback.on_exception(trainer, model, RuntimeError("validation batch failed"))

    state = callback.state_dict()
    resumed = EMAWeightAveragingCallback(
        _config(decay=0.5, decay_warmup_tau=0.0, update_starting_at_epoch=0)
    )
    resumed.load_state_dict(state)
    _start(resumed, copy.deepcopy(model))

    assert resumed.updates == 2
    assert resumed._pending_epoch_update
    assert all(torch.equal(resumed.averaged[k], averaged[k]) for k in averaged)
