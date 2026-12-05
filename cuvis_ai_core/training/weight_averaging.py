"""Weight averaging of the trained weights (``CallbacksConfig.ema_weight_averaging``).

``EMAWeightAveragingCallback`` keeps an exponential moving average of every trainable
parameter and floating-point buffer of the trained module. It updates after an optimizer
step when ``update_every_n_steps`` and ``update_starting_at_step`` allow it (a batch that
only accumulates gradients leaves the weights, and so the average, alone) and, with
``update_starting_at_epoch``, once more at the end of every eligible training epoch. The
``n``-th update computes ``average = average * d + live * (1 - d)`` with
``d = decay * (1 - exp(-n / tau))`` (``d = decay`` for ``tau == 0``); the first update
copies the live weights. This is the update of ``torch.optim.swa_utils.AveragedModel``
with ``use_buffers=True`` and the decay rule of RF-DETR's and Ultralytics' model EMA.

With ``evaluate_with: averaged`` (the default) validation and test run on the average
(swapped in for the pass, the live weights restored after it), so the logged metrics and
the best-checkpoint choice are the average's; at the end of training the average replaces
the live weights, and ``GradientTrainer.load_best_checkpoint`` applies the average saved
with the best checkpoint. With ``evaluate_with: live`` everything runs on the live weights
and the average is only kept in the checkpoints
(``EMAWeightAveragingCallback.state_dict``). An evaluation pass swaps the average in
only during a fit and during a ``validate()`` or ``test()`` that loaded it from its
checkpoint; once that run ends (``teardown``) or fails (``on_exception``), a later pass on
the same trainer scores the module as it is, and the average moves off the training device
but stays readable on the callback. With ``evaluate_with: averaged`` a checkpoint written
from ``on_train_end`` on, or after a run has ended, holds no average, since the module then
holds other weights than the live ones the average belongs to (the applied average, the
post-fit weights, a loaded checkpoint); one written on a failure keeps it, so the run
resumes it. With ``evaluate_with: live`` every checkpoint keeps it. The averaged
set is the trainable tensors when the fit starts; a parameter frozen later keeps its
average, one made trainable later keeps its live value.

The epoch-end update is deferred: ``on_train_epoch_end`` only marks it pending for the
epoch that just ended, and the next ``on_train_epoch_start`` (or ``on_train_end`` for the
last epoch) applies it. A checkpoint written at validation end, or at an epoch end that
follows validation directly, therefore holds the average that was actually validated,
never one moved past it by an update ``ModelCheckpoint`` has not seen yet. With mid-epoch
validation and an explicit ``save_on_train_epoch_end=True``, later steps move the average
after it was scored, exactly as they move the live weights in plain Lightning.

The nearest built-in is Lightning's own ``EMAWeightAveraging``
(``pytorch_lightning.callbacks.weight_averaging``), which this callback differs from in
five ways: it averages trainable parameters and float buffers only, where the built-in
deep-copies the whole module through ``AveragedModel`` (frozen backbones included); it
offers a decay warm-up (``decay_warmup_tau``), which the built-in has none of without a
custom ``avg_fn``; it offers ``evaluate_with: live``, where the built-in always validates
and finally applies the average; it keeps the live weights in ``checkpoint["state_dict"]``
and the average under the callback's own checkpoint state, where the built-in writes the
average into ``state_dict`` and the live weights under ``current_model_state``; and it
defers the epoch-end update as described above, where the built-in applies it in
``on_train_epoch_end``, before ``ModelCheckpoint`` saves, so with
``update_starting_at_epoch`` set an epoch-end checkpoint of the built-in holds an average
one update past the one that was validated. The gaps are filed upstream as
https://github.com/Lightning-AI/pytorch-lightning/issues/22310 (the epoch-end order, with a
fix proposed in https://github.com/Lightning-AI/pytorch-lightning/pull/22330) and
https://github.com/Lightning-AI/pytorch-lightning/issues/22311 (trainable-only averaging,
the decay warm-up and validation on the live weights; the warm-up is proposed in
https://github.com/Lightning-AI/pytorch-lightning/pull/22331). The fifth difference, the
checkpoint layout, is not filed: core would read the built-in's layout. Closing the two
issues is necessary and not sufficient: the built-in also copies everything the trainer
module holds (pipeline, datamodule, monitors, callbacks), leaves the average on the module
when a validation raises, and swaps it in for validation only. ``TODOS.md`` lists every
condition under which core switches to the built-in and this module goes.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from loguru import logger
from pytorch_lightning import Callback, LightningModule, Trainer
from pytorch_lightning.trainer.states import TrainerFn

#: Key of the callback's state in a Lightning checkpoint (``checkpoint["callbacks"]``).
WEIGHT_AVERAGING_STATE_KEY = "EMAWeightAveragingCallback"


def tensors_to_average(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    """The averaged tensors of ``module`` by name: trainable parameters, float buffers."""
    tensors: dict[str, torch.Tensor] = {
        name: p for name, p in module.named_parameters() if p.requires_grad
    }
    tensors.update(
        {name: b for name, b in module.named_buffers() if b.is_floating_point()}
    )
    return tensors


def _named_tensors(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Every parameter and floating-point buffer of ``module`` by name, frozen or not.

    The lookup for tensors that are already averaged: a parameter frozen after the
    average started (``Node.freeze``), or frozen in a model rebuilt for evaluation,
    keeps its average.
    """
    tensors: dict[str, torch.Tensor] = dict(module.named_parameters())
    tensors.update(
        {name: b for name, b in module.named_buffers() if b.is_floating_point()}
    )
    return tensors


@torch.no_grad()
def copy_into(module: torch.nn.Module, values: dict[str, torch.Tensor]) -> list[str]:
    """Copy ``values`` into the matching tensors of ``module``; returns the missing names."""
    targets = _named_tensors(module)
    missing = [name for name in values if name not in targets]
    for name, value in values.items():
        target = targets.get(name)
        if target is not None:
            target.copy_(value.to(device=target.device, dtype=target.dtype))
    return missing


class EMAWeightAveragingCallback(Callback):
    """Keeps, evaluates and applies the moving average of the trained weights.

    Parameters
    ----------
    config : EMAWeightAveragingConfig
        ``decay``, ``decay_warmup_tau``, ``update_every_n_steps``,
        ``update_starting_at_step``, ``update_starting_at_epoch`` and ``evaluate_with``
        (see :class:`cuvis_ai_schemas.training.callbacks.EMAWeightAveragingConfig`).
    """

    def __init__(self, config: Any) -> None:
        super().__init__()
        self.decay = float(config.decay)
        self.decay_warmup_tau = float(config.decay_warmup_tau)
        self.update_every_n_steps = int(config.update_every_n_steps)
        self.update_starting_at_step = (
            int(config.update_starting_at_step)
            if config.update_starting_at_step is not None
            else None
        )
        self.update_starting_at_epoch = (
            int(config.update_starting_at_epoch)
            if config.update_starting_at_epoch is not None
            else None
        )
        self.evaluate_with = str(config.evaluate_with)
        self.averaged: dict[str, torch.Tensor] = {}
        self.updates = 0
        self._last_step = 0
        self._pending_epoch_update = False
        self._live_backup: dict[str, torch.Tensor] | None = None
        self._resumed_state: dict[str, Any] | None = None
        # True while a run uses the average: a fit, or an evaluation that loaded it
        # from its checkpoint. Only then does an evaluation pass swap it in.
        self._active = False
        # True while the module holds the live weights the average belongs to: from the
        # start of a run that uses it until on_train_end puts it on the module or the
        # run ends; a failure keeps it. With evaluate_with: averaged, checkpoints carry
        # the average only then (see state_dict).
        self._saves_average = False

    @property
    def state_key(self) -> str:
        """Fixed checkpoint key, so the best-checkpoint restore can find the average."""
        return WEIGHT_AVERAGING_STATE_KEY

    # -- lifecycle ---------------------------------------------------------------
    def _consume_resumed_state(self, pl_module: LightningModule) -> None:
        """Apply a resumed checkpoint's average to the tensors both sides know.

        Averaged names the module lacks are dropped; a parameter that is frozen now keeps
        its saved average. A trainable tensor the saved average does not cover (a
        parameter made trainable after the checkpoint was written) starts its average
        from the live value, as on a fresh fit. Both gaps are logged. The average takes
        the live tensor's device and dtype, so a run resumed at another precision keeps
        averaging.
        """
        resumed = self._resumed_state
        if resumed is None:
            return
        named = _named_tensors(pl_module)
        live = tensors_to_average(pl_module)
        resumed_averaged = resumed["averaged"]
        missing = [name for name in resumed_averaged if name not in named]
        if missing:
            logger.warning(
                f"The resumed weight average names {len(missing)} tensors the model "
                f"lacks ({', '.join(missing[:3])}); the matching ones were applied."
            )
        uncovered = [name for name in live if name not in resumed_averaged]
        if uncovered:
            logger.warning(
                f"The resumed weight average does not cover {len(uncovered)} tensors "
                f"of the model ({', '.join(uncovered[:3])}); their average starts "
                "from the live weights."
            )
        self.averaged = {
            name: value.to(device=named[name].device, dtype=named[name].dtype).clone()
            for name, value in resumed_averaged.items()
            if name in named
        }
        self.averaged.update({name: live[name].detach().clone() for name in uncovered})
        self.updates = int(resumed["updates"])
        self._last_step = int(resumed["last_step"])
        self._pending_epoch_update = bool(resumed.get("pending_epoch_update", False))
        self._resumed_state = None
        self._active = True
        self._saves_average = True

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Start the average from the live weights, or from a resumed checkpoint."""
        if self._resumed_state is not None:
            self._consume_resumed_state(pl_module)
            return
        live = tensors_to_average(pl_module)
        self.averaged = {name: t.detach().clone() for name, t in live.items()}
        self.updates = 0
        self._last_step = int(trainer.global_step)
        self._pending_epoch_update = False
        self._active = True
        self._saves_average = True

    def on_validation_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Apply a resumed average for a standalone ``validate()`` (outside ``fit()``).

        ``on_fit_start`` is the only other place a resumed state is consumed, and
        Lightning never calls it for ``trainer.validate(ckpt_path=...)``, so a
        resumed state would otherwise sit unused and the run would score the live
        weights instead of the one the checkpoint was chosen by. A pending epoch
        update from the resumed state is never drained here: only a training epoch
        boundary (``on_train_epoch_start``, ``on_train_end``) may apply it.
        """
        if self._resumed_state is not None and trainer.state.fn != TrainerFn.FITTING:
            self._consume_resumed_state(pl_module)

    def on_test_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Apply a resumed average for a standalone ``test()``; see ``on_validation_start``."""
        if self._resumed_state is not None and trainer.state.fn != TrainerFn.FITTING:
            self._consume_resumed_state(pl_module)

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        """Update once per optimizer step, following Lightning's own cadence rule.

        ``trainer.global_step`` counts optimizer steps taken so far (1 after the
        first); the zero-based ``step_idx`` makes it consistent with the epoch index
        Lightning's own ``EMAWeightAveraging`` uses.
        """
        step = int(trainer.global_step)
        if step <= self._last_step:
            return
        self._last_step = step
        step_idx = step - 1
        meets_frequency = (
            self.update_every_n_steps > 0 and step_idx % self.update_every_n_steps == 0
        )
        meets_threshold = (
            self.update_starting_at_step is None
            or step_idx >= self.update_starting_at_step
        )
        if meets_frequency and meets_threshold:
            self.update(pl_module)

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Mark the epoch-end update pending for the epoch that just ended.

        The update itself is deferred to the next ``on_train_epoch_start`` (or
        ``on_train_end`` for the last epoch), so a checkpoint written here, or at an
        epoch end that follows validation directly, holds the average it was just
        validated with rather than one moved past that point.
        """
        epoch = int(trainer.current_epoch)
        if (
            self.update_starting_at_epoch is not None
            and epoch >= self.update_starting_at_epoch
        ):
            self._pending_epoch_update = True

    def on_train_epoch_start(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        """Apply a pending epoch-end update from the epoch that just ended."""
        if self._pending_epoch_update:
            self._pending_epoch_update = False
            self.update(pl_module)

    def on_validation_epoch_start(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        """Validate on the average."""
        self._swap_in(pl_module)

    def on_validation_epoch_end(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        """Restore the live weights before the checkpoint is written."""
        self._swap_out(pl_module)

    def on_test_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Test on the average."""
        self._swap_in(pl_module)

    def on_test_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Restore the live weights after a test pass."""
        self._swap_out(pl_module)

    def on_train_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Flush a pending last-epoch update, then leave the evaluated weights.

        This runs before any ``PostFitCallback`` placed after it (``trainers.py``
        keeps every averaging callback ahead of the first ``PostFitCallback``), so
        the restore, calibration and evaluation that follow see the final average.
        """
        if self._pending_epoch_update:
            self._pending_epoch_update = False
            self.update(pl_module)
        self._swap_out(pl_module)
        if self.evaluate_with == "averaged" and self.updates > 0:
            copy_into(pl_module, self.averaged)
            self._saves_average = False

    def on_exception(
        self, trainer: Trainer, pl_module: LightningModule, exception: BaseException
    ) -> None:
        """Put the live weights back when a run fails, and end the run's use of the average.

        Lightning skips ``on_validation_epoch_end`` and ``on_test_epoch_end`` when a
        batch raises, so the average would otherwise stay on the module, and a gRPC
        session keeps that module for its next calls. Lightning calls no ``teardown``
        after a failure, so this hook also does what ``teardown`` does.
        """
        self._swap_out(pl_module)
        self._release()

    def teardown(
        self, trainer: Trainer, pl_module: LightningModule, stage: str
    ) -> None:
        """End the run's use of the average once a fit, validation or test is over.

        A later ``validate()`` or ``test()`` on the same trainer then scores the module
        as it is (after a fit: as the post-fit step left it, restored and calibrated)
        instead of swapping this run's average back in; a ``ckpt_path`` with its own
        average loads that one. The average stays readable on the callback; with
        ``evaluate_with: averaged`` a checkpoint saved afterwards holds none (see
        :meth:`state_dict`).
        """
        self._swap_out(pl_module)
        self._release()
        self._saves_average = False

    def _release(self) -> None:
        """Stop swapping the average in and move it off the training device.

        Lightning moves the module, not this callback's tensors, to the CPU at the end
        of a run; the average would otherwise hold its copy on the device for as long
        as the trainer lives (a gRPC session keeps it). A checkpoint's average that the
        run loaded but never applied (an evaluation whose loader is empty, a failure
        before its start hook) is dropped, so a later run without a checkpoint never
        picks it up.
        """
        self._active = False
        self._resumed_state = None
        self.averaged = {name: value.cpu() for name, value in self.averaged.items()}

    # -- averaging ------------------------------------------------------------------
    @torch.no_grad()
    def update(self, pl_module: torch.nn.Module) -> None:
        """Apply one update of the average towards the live weights."""
        live = _named_tensors(pl_module)
        if self.updates == 0:
            for name, value in self.averaged.items():
                value.copy_(live[name].detach())
        else:
            n = self.updates + 1
            d = (
                self.decay * (1.0 - math.exp(-n / self.decay_warmup_tau))
                if self.decay_warmup_tau > 0
                else self.decay
            )
            # average * d + live * (1 - d), in place. Not lerp_: it turns equal -inf
            # entries (an attention mask) into NaN. d == 1 leaves the average as it is.
            if d < 1.0:
                for name, value in self.averaged.items():
                    value.mul_(d).add_(live[name].detach(), alpha=1.0 - d)
        self.updates += 1

    def _swap_in(self, pl_module: torch.nn.Module) -> None:
        """Put the average on the module for an evaluation pass, keeping the live weights."""
        if (
            not self._active
            or self.evaluate_with != "averaged"
            or self.updates == 0
            or self._live_backup is not None
        ):
            return
        live = _named_tensors(pl_module)
        self._live_backup = {
            name: live[name].detach().clone() for name in self.averaged
        }
        copy_into(pl_module, self.averaged)

    def _swap_out(self, pl_module: torch.nn.Module) -> None:
        """Put the live weights kept by :meth:`_swap_in` back on the module."""
        if self._live_backup is None:
            return
        copy_into(pl_module, self._live_backup)
        self._live_backup = None

    # -- checkpoint state -----------------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        """The average, the update count and the evaluated weights, for the checkpoint.

        With ``evaluate_with: averaged`` it is empty (Lightning then writes no state
        for this callback) unless the module holds the live weights the average
        belongs to: from ``on_train_end`` on (a ``save_last`` that ``ModelCheckpoint``
        writes there included) the module holds the applied average and the post-fit
        weights, after a run's ``teardown`` it holds whatever was evaluated or loaded
        last, and an average saved beside those weights would be swapped over them when
        that checkpoint is evaluated. A failed run keeps it, since the module is back on
        its live weights, so a checkpoint written on the failure
        (``OnExceptionCheckpoint``, ``ModelCheckpoint(save_on_exception=True)``)
        resumes the average. With ``evaluate_with: live`` the average never reaches the
        module or an evaluation, so it is always written and a resumed run continues it.
        """
        if self.evaluate_with == "averaged" and not self._saves_average:
            return {}
        return {
            "averaged": {
                name: value.detach().cpu() for name, value in self.averaged.items()
            },
            "updates": int(self.updates),
            "last_step": int(self._last_step),
            "evaluate_with": self.evaluate_with,
            "pending_epoch_update": bool(self._pending_epoch_update),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Keep a resumed average until the fit starts (the module is not ready yet)."""
        if state_dict:
            self._resumed_state = state_dict
