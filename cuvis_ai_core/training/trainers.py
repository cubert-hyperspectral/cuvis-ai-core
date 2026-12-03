"""External trainer orchestrators for cuvis.ai graphs."""

import threading
from pathlib import Path
from collections.abc import Mapping, Sequence
from typing import Any

import pytorch_lightning as pl
import torch
from loguru import logger
from pytorch_lightning.callbacks import ModelCheckpoint
from torch.optim import Optimizer

from cuvis_ai_core.node.node import Node
from cuvis_ai_core.pipeline.pipeline import CuvisPipeline
from cuvis_ai_core.training.config import (
    CalibrationConfig,
    TrainingConfig,
    create_callbacks_from_config,
)
from cuvis_ai_core.training.evaluation import (
    EvaluationSummary,
    TrainingCancelled,
    batch_frames,
    default_metric_nodes,
    evaluate_split,
    frame_total,
)
from cuvis_ai_core.training.callbacks import build_runtime_callbacks
from cuvis_ai_core.training.weight_averaging import (
    WEIGHT_AVERAGING_STATE_KEY,
    EMAWeightAveragingCallback,
    copy_into,
)
from cuvis_ai_core.training.post_fit import (
    CheckpointRestored,
    EmitFn,
    FrameProgress,
    PostFitCallback,
    TrainEvent,
    TrainHook,
    log_event,
)
from cuvis_ai_schemas.enums import ExecutionStage
from cuvis_ai_schemas.execution import Context, InputStream


class GradientTrainer(pl.LightningModule):
    """Gradient-based trainer with explicit loss and metric handling.

    Parameters
    ----------
    pipeline : CuvisPipeline
        Computation pipeline
    datamodule : LightningDataModule
        Data module
    loss_nodes : list[Node]
        List of loss nodes whose outputs should be summed for backpropagation.
        Each loss node should output {"loss": scalar} or multiple scalar outputs.
    metric_nodes : list[Node], optional
        List of metric nodes whose outputs should be logged during validation/testing.
        Each metric node should output {"metrics": list[Metric]}.
    training_config : TrainingConfig, optional
        Full training configuration: the ``pl.Trainer`` keyword arguments plus the
        optimizer, scheduler, and callbacks. Defaults to ``TrainingConfig()``.
    monitors : list, optional
        List of monitoring objects (TensorBoard, etc.)
    calibration : CalibrationConfig, optional
        The trainrun's calibration block, for the post-fit calibration this trainer
        installs when the caller passes no ``PostFitCallback`` of its own.

    Examples
    --------
    >>> # Define loss and metric nodes
    >>> bce_loss = AnomalyBCEWithLogits(name="bce", weight=1.0)
    >>> entropy_loss = SelectorEntropyRegularizer(name="entropy", weight=0.01)
    >>> iou_metric = AnomalyDetectionMetrics(name="detection")
    >>>
    >>> # Connect in pipeline
    >>> pipeline.connect(
    ...     (predictions, bce_loss.predictions),
    ...     (targets, bce_loss.targets),
    ...     (selector_weights, entropy_loss.weights),
    ...     (predictions, iou_metric.predictions),
    ...     (targets, iou_metric.targets),
    ... )
    >>>
    >>> # Create trainer with explicit node lists
    >>> trainer = GradientTrainer(
    ...     pipeline=pipeline,
    ...     datamodule=datamodule,
    ...     loss_nodes=[bce_loss, entropy_loss],
    ...     metric_nodes=[iou_metric],
    ...     training_config=cfg,
    ... )
    >>> trainer.fit()

    Logged Metrics
    --------------
    Training:
        - train_loss: Sum of all losses (for backpropagation)
        - train/{node.name}: Individual loss components (e.g., train/bce, train/entropy)
        - train/{node.name}_{port}: If loss node has multiple outputs (e.g., train/bce_loss1)

    Validation:
        - val_loss: Sum of all losses
        - val/{node.name}: Individual loss components
        - {node.name}_{metric.name}: All metrics (e.g., detection_anomaly/iou)
        - {node.name}_{metric.name}_1: If duplicate names occur

    Testing:
        - test_loss: Sum of all losses (if loss nodes execute in test stage)
        - test/{node.name}: Individual loss components
        - {node.name}_{metric.name}: All metrics
    """

    def __init__(
        self,
        pipeline: CuvisPipeline,
        datamodule: pl.LightningDataModule,
        loss_nodes: list[Node],
        metric_nodes: list[Node] | None = None,
        training_config: TrainingConfig | None = None,
        monitors: list | None = None,
        callbacks: list | None = None,
        calibration: CalibrationConfig | None = None,
    ) -> None:
        super().__init__()

        # Register graph's modules so Lightning can move them to correct device
        # Without this, graph nodes stay on CPU while trainer moves to CUDA
        self.pipeline_modules = pipeline.torch_layers
        # This copy of the module list is what Lightning moves, checkpoints and
        # optimizes; a node connected from now on would be missing from all three.
        pipeline.freeze_structure("GradientTrainer")
        self.pipeline = pipeline
        self.datamodule = datamodule
        self.loss_nodes = loss_nodes
        self.metric_nodes = metric_nodes or []
        # A node declaring POOLED_METRIC_NAMES must also expose pooled_metrics(), or those
        # names would be skipped in the per-batch path and never logged at epoch end. Fail
        # loud on the mismatch instead of silently dropping the metric.
        for metric_node in self.metric_nodes:
            pooled_names = getattr(metric_node, "POOLED_METRIC_NAMES", frozenset())
            if pooled_names and not callable(
                getattr(metric_node, "pooled_metrics", None)
            ):
                raise TypeError(
                    f"Metric node '{metric_node.name}' declares POOLED_METRIC_NAMES "
                    f"{set(pooled_names)} but has no pooled_metrics() method, so those "
                    "metrics would never be logged."
                )
        # The ports the step functions read back after a forward. Everything
        # else may be dropped mid-forward (free_consumed_ports=True), so a loss
        # or metric output that some downstream node also consumes stays put.
        self._retained_ports: frozenset[tuple[str, str]] = frozenset(
            (node.name, port_name)
            for node in (*self.loss_nodes, *self.metric_nodes)
            for port_name in getattr(node, "OUTPUT_SPECS", {})
        )
        self.training_config = training_config or TrainingConfig()
        self.optimizer_config = self.training_config.optimizer
        self.scheduler_config = self.training_config.scheduler
        self.monitors = monitors or []
        self.callbacks = callbacks or []
        self.calibration = calibration
        self.trainer = None  # Store trainer instance for reuse in test()

    def fit(self) -> None:
        """Start training using PyTorch Lightning.

        Unified API - both GradientTrainer and StatisticalTrainer use .fit()
        """

        # Re-seed here as a fallback for direct GradientTrainer users who bypass
        # the restore/gRPC orchestration (which seeds before building the pipeline
        # and datamodule, the point where weight init and data splitting happen).
        pl.seed_everything(self.training_config.seed, workers=True)

        config_callbacks = self.training_config.callbacks
        logger.info("=" * 60)
        logger.info(
            f"Training: max_epochs={self.training_config.max_epochs}, "
            f"optimizer={self.optimizer_config.name}(lr={self.optimizer_config.lr})"
        )
        if config_callbacks and config_callbacks.early_stopping:
            es = config_callbacks.early_stopping[0]
            logger.info(
                f"EarlyStopping: {es.monitor} (patience={es.patience}, mode={es.mode})"
            )
        logger.info("=" * 60)

        self.trainer = self._build_trainer(for_fit=True)
        self.trainer.fit(model=self, datamodule=self.datamodule)

    def load_best_checkpoint(self) -> CheckpointRestored:
        """Load the best checkpoint of this fit into the live nodes.

        Reads the checkpoint callback's ``best_model_path`` and, before touching the
        model, checks the file's state dict against this module's: the same keys and the
        same shape per key. A missing callback or file, an unreadable file or a mismatch
        leaves the final epoch's weights in place and says why in the returned record.
        The copy goes through ``nn.Module.load_state_dict`` into the modules the pipeline
        nodes share (``pipeline_modules`` aliases them), so ``Node.load_state_dict`` is
        not involved and the fitted flags this process set stay. A failure during the
        copy is fatal for the run: the pre-checks make it unreachable for a checkpoint
        this module wrote, and a half-loaded model must never be calibrated or saved.
        When the run evaluated a weight average (``evaluate_with: averaged``), the
        average saved with the checkpoint replaces the live weights after the copy.
        """
        # LightningModule.trainer raises when no trainer is attached; read the slot.
        trainer = getattr(self, "_trainer", None)
        callback = (
            getattr(trainer, "checkpoint_callback", None)
            if trainer is not None
            else None
        )
        if callback is None:
            return CheckpointRestored(False, reason="no checkpoint callback")
        path = str(getattr(callback, "best_model_path", "") or "")
        if not path or not Path(path).is_file():
            return CheckpointRestored(False, reason="no checkpoint was saved")
        try:
            checkpoint = torch.load(
                path, map_location=self.pipeline.device, weights_only=True
            )
            state = checkpoint["state_dict"]
        except Exception as exc:  # noqa: BLE001 - the final epoch's weights stay
            logger.warning(
                f"Best checkpoint {path} could not be read ({exc!r}); keeping the final epoch."
            )
            return CheckpointRestored(
                False, path=path, reason=f"{type(exc).__name__}: {exc}"
            )
        current = self.state_dict()
        if set(state) != set(current):
            return CheckpointRestored(
                False, path=path, reason="checkpoint keys differ from the model"
            )
        mismatched = [
            key for key in state if tuple(state[key].shape) != tuple(current[key].shape)
        ]
        if mismatched:
            return CheckpointRestored(
                False,
                path=path,
                reason=f"shape mismatch for {', '.join(mismatched[:3])}",
            )
        self.load_state_dict(state, strict=True)
        self._apply_checkpoint_average(checkpoint, path)
        score = getattr(callback, "best_model_score", None)
        logger.info(
            f"Best checkpoint restored from {path} (epoch {checkpoint.get('epoch')})"
        )
        return CheckpointRestored(
            True,
            path=path,
            epoch=int(checkpoint.get("epoch", -1)),
            monitor=str(getattr(callback, "monitor", "") or ""),
            score=float(score) if score is not None else None,
        )

    def _apply_checkpoint_average(
        self, checkpoint: Mapping[str, Any], path: str
    ) -> None:
        """Put the weight average saved with ``checkpoint`` on the module, when it was evaluated.

        A checkpoint of a run with ``evaluate_with: averaged`` was chosen by the metrics
        of its weight average, so the average (not the live weights it also holds) is
        what the post-fit steps calibrate, evaluate and save.
        """
        state = (checkpoint.get("callbacks") or {}).get(WEIGHT_AVERAGING_STATE_KEY)
        if not state:
            config_callbacks = getattr(self.training_config, "callbacks", None)
            ema_weight_averaging = getattr(
                config_callbacks, "ema_weight_averaging", None
            )
            if (
                ema_weight_averaging is not None
                and str(getattr(ema_weight_averaging, "evaluate_with", ""))
                == "averaged"
            ):
                logger.warning(
                    f"{path} was chosen by its weight average's metrics, but the "
                    "checkpoint file has no weight-averaging state (ModelCheckpoint "
                    "with save_weights_only=True drops it); using its live weights."
                )
            return
        if (
            state.get("evaluate_with") != "averaged"
            or int(state.get("updates", 0)) == 0
        ):
            return
        missing = copy_into(self, state.get("averaged") or {})
        if missing:
            logger.warning(
                f"The weight average in {path} names {len(missing)} tensors the model lacks "
                f"({', '.join(missing[:3])}); the matching ones were applied."
            )
        logger.info(
            f"Weight average of {path} applied ({state.get('updates')} updates)"
        )

    def _build_trainer(self, *, for_fit: bool = False) -> pl.Trainer:
        """Construct a ``pl.Trainer`` from the stored training configuration.

        Used by ``fit()`` (``for_fit=True``) and lazily by ``validate()``/``test()``
        when no trainer exists in this process yet (evaluating a restored pipeline).
        """
        config_callbacks = self.training_config.callbacks

        # The pl.Trainer keyword arguments (explicit allowlist; callbacks
        # handled below).
        trainer_kwargs = self.training_config.to_lightning_kwargs()

        # Callbacks: explicit ones passed to __init__ win (e.g. the gRPC progress
        # stream); otherwise build them from the config. The runtime callbacks
        # (memory log, cache release, the post-fit lifecycle) are installed here
        # for every fit, so a direct fit() gets them too; a type the caller
        # already passed (the gRPC PostFitCallback with its queue sink) is kept
        # and not doubled.
        if self.callbacks:
            callbacks = list(self.callbacks)
        elif config_callbacks is not None:
            callbacks = list(create_callbacks_from_config(config_callbacks))
        else:
            callbacks = []
        present = {type(callback) for callback in callbacks}
        callbacks.extend(
            callback
            for callback in build_runtime_callbacks(
                self.training_config, calibration=self.calibration
            )
            if type(callback) not in present
        )
        # The merge above can append an EMAWeightAveragingCallback after a caller-supplied
        # PostFitCallback (self.callbacks already had one, so its type was
        # "present" and build_runtime_callbacks' own PostFitCallback was
        # skipped, but its EMAWeightAveragingCallback was not). Move every
        # EMAWeightAveragingCallback ahead of the first PostFitCallback: its
        # on_train_end has to run first, or the average overwrites the weights the
        # post-fit step just restored.
        averaging_callbacks = [
            callback
            for callback in callbacks
            if isinstance(callback, EMAWeightAveragingCallback)
        ]
        post_fit_index = next(
            (
                i
                for i, callback in enumerate(callbacks)
                if isinstance(callback, PostFitCallback)
            ),
            None,
        )
        if averaging_callbacks and post_fit_index is not None:
            rest = [
                callback
                for callback in callbacks
                if callback not in averaging_callbacks
            ]
            insert_at = next(
                i
                for i, callback in enumerate(rest)
                if isinstance(callback, PostFitCallback)
            )
            callbacks = rest[:insert_at] + averaging_callbacks + rest[insert_at:]
        # A weights-only checkpoint drops the callbacks' state, the average included, so
        # a run that picks its best checkpoint by the average's metrics could not put
        # that average back after the fit: the post-fit steps would calibrate, evaluate
        # and save live weights that were never validated.
        if (
            for_fit
            and any(
                callback.evaluate_with == "averaged" for callback in averaging_callbacks
            )
            and any(
                isinstance(callback, ModelCheckpoint) and callback.save_weights_only
                for callback in callbacks
            )
        ):
            raise ValueError(
                "callbacks.ema_weight_averaging with evaluate_with: averaged needs "
                "checkpoints that keep the weight average, but a ModelCheckpoint has "
                "save_weights_only=True, which drops it. Set save_weights_only to false, "
                "or evaluate_with to live."
            )
        trainer_kwargs["callbacks"] = callbacks

        # Automatic checkpointing: enable whenever a checkpoint callback is
        # configured, independent of how callbacks were supplied.
        if config_callbacks is not None and config_callbacks.checkpoint is not None:
            trainer_kwargs["enable_checkpointing"] = True

        return pl.Trainer(**trainer_kwargs)

    def _ensure_trainer(self) -> bool:
        """Lazily build the trainer for evaluation without a prior ``fit()``.

        Returns True when a trainer had to be built (no ``fit()`` ran in this
        process). The caller owns the model state in that case: restored
        weights are evaluated as-is, untrained weights score garbage.
        """
        # LightningModule.trainer is a property that RAISES when the module is
        # not attached to a trainer yet (it never returns the None assigned in
        # __init__), so "no trainer" must be detected via the exception.
        try:
            attached = self.trainer
        except RuntimeError:
            attached = None
        if attached is not None:
            return False
        logger.warning(
            "Evaluation requested without a prior fit() in this process; "
            "evaluating the current model state. Make sure trained weights "
            "were loaded into the pipeline (or pass a Lightning ckpt_path)."
        )
        self.trainer = self._build_trainer()
        return True

    def validate(self, ckpt_path: str | None = None) -> Sequence[Mapping[str, float]]:
        """Run validation evaluation.

        Works without a prior ``fit()``: a trainer is then built lazily from
        the training config and the *current* model state is evaluated, so the
        caller must have loaded trained weights first.

        Parameters
        ----------
        ckpt_path : str | None
            Checkpoint path to load. Use "best" to load the best checkpoint,
            or None to validate with current model state.

        Returns
        -------
        Sequence[Mapping[str, float]]
            Sequence of mappings containing validation metrics.
        """
        self._ensure_trainer()

        self.datamodule.setup(stage="val")
        # weights_only explicitly: Lightning otherwise leaves it to torch's default,
        # which TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD can turn off.
        return self.trainer.validate(
            model=self,
            datamodule=self.datamodule,
            ckpt_path=ckpt_path,
            weights_only=True,
        )

    def test(self, ckpt_path: str | None = "best") -> Sequence[Mapping[str, float]]:
        """Run test evaluation, loading best checkpoint if available.

        Reuses the trainer instance from fit() to maintain callback state and
        enable checkpoint loading. If a ModelCheckpoint callback was used during
        training, this will automatically load the best checkpoint.

        Works without a prior ``fit()``: a trainer is then built lazily from
        the training config and the *current* model state is evaluated (the
        ``"best"`` default degrades to ``None``, since a trainer that never
        ran fit() has no best checkpoint), so the caller must have loaded
        trained weights first.

        Parameters
        ----------
        ckpt_path : str | None
            Checkpoint path to load. Use "best" to load the best checkpoint saved
            during training, or None to test with current model state.

        Returns
        -------
        Sequence[Mapping[str, float]]
            Sequence of mappings containing test metrics. Each mapping maps
            metric names (e.g., 'test_loss', 'metrics_anomaly/iou') to their float values.
            Typically contains one mapping with all test metrics.

        Examples
        --------
        >>> grad_trainer = GradientTrainer(...)
        >>> grad_trainer.fit()
        >>> test_results = grad_trainer.test()  # Loads best checkpoint if available
        >>> # test_results = [{'test_loss': 0.123, 'metrics_anomaly/iou': 0.95, ...}]
        """
        if self._ensure_trainer() and ckpt_path == "best":
            ckpt_path = None

        self.datamodule.setup(stage="test")
        return self.trainer.test(
            model=self,
            datamodule=self.datamodule,
            ckpt_path=ckpt_path,
            weights_only=True,
        )

    def _collect_losses(
        self,
        node_outputs: dict[str, dict[str, Any]],
        stage: str,
        epoch: int,
        batch_idx: int,
    ) -> torch.Tensor:
        """Collect and log losses from loss_nodes.

        Parameters
        ----------
        node_outputs : dict[str, dict[str, Any]]
            Restructured graph outputs with node_id as primary key.
            Created by restructure_output_to_node_dict() for O(1) access.
        stage : str
            Execution stage: "train", "val", "test"
        epoch : int
            Current epoch number
        batch_idx : int
            Current batch index

        Returns
        -------
        torch.Tensor
            Sum of all losses for backpropagation
        """
        all_losses = []
        loss_name_counter: dict[str, int] = {}  # Track duplicate names

        for loss_node in self.loss_nodes:
            # O(1) lookup instead of O(n_outputs) iteration
            loss_outputs = node_outputs.get(loss_node.name, {})

            # Warn on first batch of first epoch if multiple outputs
            if epoch == 0 and batch_idx == 0 and len(loss_outputs) > 1:
                logger.warning(
                    f"Loss node '{loss_node.name}' produces multiple outputs: "
                    f"{list(loss_outputs.keys())}. All outputs will be summed for backpropagation."
                )

            # Collect and log each loss output
            for port_name, loss_val in loss_outputs.items():
                all_losses.append(loss_val)

                # Generate base log name
                if len(loss_outputs) == 1:
                    base_name = f"{stage}/{loss_node.name}"
                else:
                    base_name = f"{stage}/{loss_node.name}_{port_name}"

                # Handle duplicate names with numeric increment
                if base_name in loss_name_counter:
                    loss_name_counter[base_name] += 1
                    log_name = f"{base_name}_{loss_name_counter[base_name]}"
                else:
                    loss_name_counter[base_name] = 0
                    log_name = base_name

                self.log(log_name, loss_val, prog_bar=True)

        # Sum all losses for backpropagation
        if all_losses:
            total_loss = torch.stack(all_losses).sum()
        elif stage == "train":
            raise ValueError("No losses collected for training stage!")
        else:
            total_loss = torch.tensor(0.0, device=self.device)
        self.log(f"{stage}_loss", total_loss, prog_bar=True)

        return total_loss

    def _collect_metrics(self, node_outputs: dict[str, dict[str, Any]]) -> None:
        """Collect and log metrics from metric_nodes.

        Parameters
        ----------
        node_outputs : dict[str, dict[str, Any]]
            Restructured graph outputs with node_id as primary key.
            Created by restructure_output_to_node_dict() for O(1) access.
        """
        if not self.metric_nodes:
            return

        metric_name_counter: dict[str, int] = {}  # Track duplicate names

        for metric_node in self.metric_nodes:
            # Metrics that pool over the whole epoch (e.g. AUROC, average
            # precision) must be reduced by a single compute() at epoch end, not
            # by averaging per-batch running values (batch-size-sensitive, and
            # badly biased at small batch sizes). Their names are skipped in the
            # per-batch path here and logged as live torchmetrics objects below.
            pooled_names = getattr(metric_node, "POOLED_METRIC_NAMES", frozenset())

            # O(1) lookup instead of O(n_outputs) iteration
            metric_outputs = node_outputs.get(metric_node.name, {}).get("metrics", [])

            # Each metric node outputs a list of Metric dataclass objects
            for metric in metric_outputs:  # list[Metric] objects
                if metric.name in pooled_names:
                    continue

                # Generate base log name: NodeName_metric_name
                base_name = f"{metric_node.name}/{metric.name}"

                # Handle duplicate names with numeric increment
                if base_name in metric_name_counter:
                    metric_name_counter[base_name] += 1
                    log_name = f"{base_name}_{metric_name_counter[base_name]}"
                else:
                    metric_name_counter[base_name] = 0
                    log_name = base_name

                self.log(log_name, metric.value, prog_bar=True)

            # Pooled metrics: log the live torchmetrics object with on_epoch=True
            # so Lightning accumulates over the epoch and logs a single pooled
            # compute() (then resets) at epoch end, exact and batch-size-invariant,
            # with no manual epoch-end hook. A metric node opts in by exposing
            # pooled_metrics() -> dict[str, torchmetrics.Metric] alongside
            # POOLED_METRIC_NAMES; nodes without it are unaffected.
            pooled_metrics = getattr(metric_node, "pooled_metrics", None)
            if pooled_metrics is not None:
                for pooled_name, metric_obj in pooled_metrics().items():
                    self.log(
                        f"{metric_node.name}/{pooled_name}",
                        metric_obj,
                        on_step=False,
                        on_epoch=True,
                        prog_bar=True,
                    )

    def _run_step(
        self,
        batch,
        batch_idx: int,
        *,
        stage: ExecutionStage,
        collect_metrics: bool,
        monitor_key: str | None,
    ) -> torch.Tensor:
        """Run the graph for one batch of ``stage`` and collect what the split needs.

        Losses land in the ``stage.value`` bucket, ``collect_metrics`` adds the
        metric nodes and ``monitor_key`` is the external monitors' key for the
        loss (``None`` logs nothing).
        """
        from cuvis_ai_core.utils.graph_helper import restructure_output_to_node_dict

        context = Context(
            stage=stage,
            epoch=self.current_epoch,
            batch_idx=batch_idx,
            global_step=self.global_step,
        )

        # Execute graph; intermediate ports are released as soon as their last
        # reader has run, only the loss/metric outputs are needed below.
        outputs = self.pipeline.forward(
            batch=batch,
            context=context,
            free_consumed_ports=True,
            keep_ports=self._retained_ports,
        )

        # Transform outputs once for efficient access (O(n) operation)
        node_outputs = restructure_output_to_node_dict(outputs)

        total_loss = self._collect_losses(
            node_outputs, stage.value, self.current_epoch, batch_idx
        )
        if collect_metrics:
            self._collect_metrics(node_outputs)

        if monitor_key is not None:
            for monitor in self.monitors:
                monitor.log(monitor_key, total_loss, step=self.global_step)

        return total_loss

    def training_step(self, batch, batch_idx) -> torch.Tensor:
        """Execute graph and collect losses for training."""
        return self._run_step(
            batch,
            batch_idx,
            stage=ExecutionStage.TRAIN,
            collect_metrics=False,
            monitor_key="train/loss",
        )

    def validation_step(self, batch, batch_idx) -> torch.Tensor:
        """Execute graph and collect losses + metrics for validation."""
        return self._run_step(
            batch,
            batch_idx,
            stage=ExecutionStage.VAL,
            collect_metrics=True,
            monitor_key="val/loss",
        )

    def test_step(self, batch, batch_idx) -> torch.Tensor:
        """Execute graph and collect losses + metrics for testing."""
        return self._run_step(
            batch,
            batch_idx,
            stage=ExecutionStage.TEST,
            collect_metrics=True,
            monitor_key=None,
        )

    def configure_optimizers(self) -> Optimizer | dict:
        """Configure optimizer and optional scheduler via the OptimizerConfig.

        Returns
        -------
        Optimizer | dict
            If no scheduler is configured, returns the optimizer.
            If a scheduler is configured, returns a dictionary with optimizer and scheduler config.
        """
        from cuvis_ai_core.training.optimizer_registry import (
            create_optimizer,
            create_scheduler,
            wrap_scheduler_for_lightning,
        )

        params = [p for p in self.pipeline.parameters() if p.requires_grad]
        optimizer = create_optimizer(self.optimizer_config, self._param_groups(params))

        scheduler = create_scheduler(
            self.scheduler_config,
            optimizer,
            self.training_config.max_epochs,
        )
        if scheduler is None:
            return optimizer

        monitor = self.scheduler_config.monitor
        wrapped_scheduler = wrap_scheduler_for_lightning(scheduler, monitor)
        return {"optimizer": optimizer, "lr_scheduler": wrapped_scheduler}

    def _param_groups(self, params: list[torch.nn.Parameter]) -> list[Any]:
        """The optimizer's parameters: the nodes' learning-rate groups, then the rest.

        Asks every node for :meth:`Node.optimizer_param_groups`. Without any group
        the plain parameter list is returned, so the optimizer is built exactly as
        before. Otherwise each group keeps its options and only its trainable
        parameters not claimed by an earlier group; the remaining trainable
        parameters form a last group at the configured learning rate.
        """
        trainable = {id(p) for p in params}
        claimed: set[int] = set()
        groups: list[dict[str, Any]] = []
        for node in self.pipeline.nodes():
            node_groups = node.optimizer_param_groups(base_lr=self.optimizer_config.lr)
            for group in node_groups or []:
                members = group["params"]
                if isinstance(members, torch.Tensor):
                    members = [members]
                accepted = []
                for member in members:
                    p = member[1] if isinstance(member, tuple) else member
                    if id(p) not in trainable or id(p) in claimed:
                        continue
                    claimed.add(id(p))
                    accepted.append(p)
                if not accepted:
                    continue
                groups.append({**group, "params": accepted})
        if not groups:
            return params
        rest = [p for p in params if id(p) not in claimed]
        if rest:
            groups.append({"params": rest})
        return groups


class StatisticalTrainer:
    """External orchestrator for statistical initialization.

    NOT a Node - it's an external orchestrator that initializes
    statistical nodes using clean port-based streams.

    This trainer:
    - Finds all nodes with requires_initial_fit=True
    - Initializes them in topological order using node.statistical_initialization()
    - Uses executor with upto_node for clean data transformation

    Examples
    --------
    >>> # Statistical initialization with unified API
    >>> stat_trainer = StatisticalTrainer(graph=graph, datamodule=datamodule)
    >>> stat_trainer.fit()  # Unified API - same as GradientTrainer
    >>>
    >>> # Run validation and test
    >>> stat_trainer.validate()
    >>> stat_trainer.test()
    """

    def __init__(
        self,
        pipeline: CuvisPipeline,
        datamodule: pl.LightningDataModule,
        stop_event: threading.Event | None = None,
        metric_nodes: Sequence[Node] | None = None,
        emit: EmitFn | None = None,
    ) -> None:
        """Initialize statistical trainer.

        Parameters
        ----------
        pipeline : CuvisPipeline
            The cuvis-ai pipeline containing statistical nodes
        datamodule : pl.LightningDataModule
            Data provider for initialization
        stop_event : threading.Event, optional
            Cooperative-cancel flag. Checked between statistical nodes and
            before each batch; when set, ``fit()`` raises
            :class:`TrainingCancelled`.
        metric_nodes : sequence of Node, optional
            The nodes ``validate()`` and ``test()`` reduce; every node with a
            ``metrics`` output port by default.
        emit : callable, optional
            Where the fit's events go (one ``STATISTICAL_NODE_START`` with the frame
            total of the train split, one ``STATISTICAL_PROGRESS`` per batch the node
            reads, one ``STATISTICAL_NODE_END``); the log by default, which prints
            one line per node's start and end. A node's own compute after its last
            batch emits nothing until its end event.
        """
        self.pipeline = pipeline
        self.datamodule = datamodule
        self.stop_event = stop_event
        self.metric_nodes = list(metric_nodes) if metric_nodes is not None else None
        self.emit: EmitFn = emit if emit is not None else log_event

    def _raise_if_cancelled(self) -> None:
        """Raise TrainingCancelled when the stop event has fired."""
        if self.stop_event is not None and self.stop_event.is_set():
            raise TrainingCancelled("Statistical training stopped via StopTrain")

    def fit(self) -> None:
        """Train all statistical nodes in topological order.

        Unified API - both GradientTrainer and StatisticalTrainer use .fit()
        """
        # Setup datamodule
        self.datamodule.setup("fit")
        train_loader = self.datamodule.train_dataloader()

        # Find nodes requiring statistical initialization
        stat_nodes = [
            node
            for node in self.pipeline.nodes()
            if getattr(node, "requires_initial_fit", False)
        ]

        if not stat_nodes:
            logger.info("No statistical nodes to train")
            return

        logger.info(f"Training {len(stat_nodes)} statistical nodes...")
        total = frame_total(train_loader)

        # The fit walks the sorted graph and runs partial forwards; a node connected
        # meanwhile would corrupt both. Keep an outer freeze (a GradientTrainer
        # built before this fit) in place afterwards.
        outer_owner = self.pipeline.structure_frozen_by
        self.pipeline.freeze_structure("StatisticalTrainer.fit")
        try:
            # Train in topological order
            for node in self.pipeline._sorted_nodes:
                if node not in stat_nodes:
                    continue

                self._raise_if_cancelled()
                self.emit(
                    TrainEvent(
                        TrainHook.STATISTICAL_NODE_START,
                        node=node.name,
                        progress=FrameProgress(0, total),
                    )
                )

                # Create port-based input stream using upto_node
                input_stream = self._create_input_stream(
                    node, train_loader, total=total
                )

                # Initialize the node from data
                node.statistical_initialization(input_stream)
                self.emit(TrainEvent(TrainHook.STATISTICAL_NODE_END, node=node.name))
        finally:
            if outer_owner is None:
                self.pipeline.unfreeze_structure()
            else:
                self.pipeline.freeze_structure(outer_owner)

        self._raise_if_cancelled()

    def validate(self) -> EvaluationSummary:
        """Run the validation split through the pipeline at the VAL stage and reduce it.

        Shares the loop of :func:`~cuvis_ai_core.training.evaluation.forward_split`
        with the post-fit steps: eval mode, no gradients, the stop check before each
        batch. Sink nodes consume their inputs inside the forward as before; the metric
        nodes are reduced the way the gradient trainer logs them, keyed
        ``<node>/<metric>``.
        """
        self.datamodule.setup(stage="val")
        return self._evaluate(self.datamodule.val_dataloader(), ExecutionStage.VAL)

    def test(self) -> EvaluationSummary:
        """Run the test split through the pipeline at the TEST stage and reduce it.

        Same contract as :meth:`validate`.
        """
        self.datamodule.setup(stage="test")
        return self._evaluate(self.datamodule.test_dataloader(), ExecutionStage.TEST)

    def _evaluate(self, loader, stage: ExecutionStage) -> EvaluationSummary:
        """Reduce the metric nodes over ``loader`` at ``stage``."""
        nodes = (
            self.metric_nodes
            if self.metric_nodes is not None
            else default_metric_nodes(self.pipeline)
        )
        return evaluate_split(
            self.pipeline,
            loader,
            stage=stage,
            metric_nodes=nodes,
            stop_event=self.stop_event,
        )

    def _create_input_stream(
        self, target_node, dataloader, *, total: int = 0
    ) -> InputStream:
        """Create port-based input stream for statistical node.

        Uses graph.forward() with upto_node to get clean transformed inputs and
        gathers the target's inputs exactly as a forward would: batch keys by port
        name, predecessor outputs through the edges, a variadic port as a list.
        One ``STATISTICAL_PROGRESS`` event per batch counts the frames handed to
        the node, from 0 for every node.

        Parameters
        ----------
        target_node : Node
            Node to create input stream for
        dataloader : DataLoader
            Source dataloader providing batches
        total : int
            The frames of the train split, 0 when unknown

        Yields
        ------
        dict[str, Any]
            Input dict with keys from target_node.INPUT_SPECS

        Raises
        ------
        RuntimeError
            If a required input's predecessor produced nothing in the partial
            forward (the predecessor does not run at the inference stage).
        """
        done = 0
        for batch in dataloader:
            self._raise_if_cancelled()

            # Move batch to pipeline device BEFORE calling forward
            batch = self.pipeline.move_batch_to_device(batch)

            # Execute ancestors, stop before target (using upto_node)
            outputs = self.pipeline.forward(
                batch=batch,
                stage=ExecutionStage.INFERENCE,
                upto_node=target_node,  # Partial execution
            )

            self._require_predecessor_outputs(target_node, outputs)
            done += batch_frames(batch)
            self.emit(
                TrainEvent(
                    TrainHook.STATISTICAL_PROGRESS,
                    node=target_node.name,
                    progress=FrameProgress(done, total),
                )
            )
            yield self.pipeline._gather_node_inputs(target_node, outputs, batch)

    def _require_predecessor_outputs(self, target_node, outputs: dict) -> None:
        """Raise when a required edge into ``target_node`` has no value to gather."""
        specs = getattr(target_node, "INPUT_SPECS", {})
        for parent in self.pipeline._graph.predecessors(target_node):
            for edge in self.pipeline._graph[parent][target_node].values():
                if (parent.name, edge["from_port"]) in outputs:
                    continue
                if getattr(specs.get(edge["to_port"]), "optional", False):
                    continue
                raise RuntimeError(
                    f"Cannot fit '{target_node.name}': its input '{edge['to_port']}' "
                    f"comes from '{parent.name}.{edge['from_port']}', which the partial "
                    f"forward did not produce (does '{parent.name}' run at the "
                    "inference stage?)"
                )
