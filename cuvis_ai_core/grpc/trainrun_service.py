"""Experiment/trainrun management service component."""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

import grpc
import torch
import yaml
from loguru import logger

from cuvis_ai_core.training.config import DataConfig, TrainingConfig, TrainRunConfig
from cuvis_ai_core.utils.path_confinement import (
    PathNotAllowedError,
    check_not_remote,
    confine_resolved,
)
from cuvis_ai_core.utils.restore import (
    _resolve_pipeline_reference,
    _resolve_splits_path_in_config,
)
from cuvis_ai_core.utils.staged_write import write_staged

from .error_handling import get_session_or_error, grpc_handler
from .session_manager import SessionManager
from .v1 import cuvis_ai_pb2


def _inside_the_roots(candidate: Path) -> bool:
    """Whether a candidate for a trainrun's pipeline may be looked at (always, without roots).

    The resolver skips a candidate outside the roots before it tests the file, so the answer
    for such a reference is 'not found' whether or not the file exists.
    """
    try:
        confine_resolved(candidate, what="trainrun pipeline", read=True)
    except PathNotAllowedError:
        return False
    return True


class TrainRunService:
    """Save and restore train run configuration."""

    def __init__(self, session_manager: SessionManager) -> None:
        self.session_manager = session_manager

    @grpc_handler("Failed to save train run")
    def save_train_run(
        self,
        request: cuvis_ai_pb2.SaveTrainRunRequest,
        context: grpc.ServicerContext,
    ) -> cuvis_ai_pb2.SaveTrainRunResponse:
        """Persist the current session TrainRunConfig to disk, optionally with weights."""
        session = get_session_or_error(
            self.session_manager, request.session_id, context
        )
        if session is None:
            return cuvis_ai_pb2.SaveTrainRunResponse(success=False)

        if not request.trainrun_path:
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details("trainrun_path is required")
            return cuvis_ai_pb2.SaveTrainRunResponse(success=False)

        trainrun_path = confine_resolved(
            Path(request.trainrun_path), what="trainrun_path"
        )
        trainrun_path.parent.mkdir(parents=True, exist_ok=True)

        # The trainrun's pipeline is persisted as a reference: the live pipeline
        # is written to a sibling YAML and the trainrun points at it by name. The
        # name stays the sibling's own even when it links elsewhere, since a
        # loader looks it up beside the trainrun.
        sibling_name = f"{trainrun_path.stem}_pipeline.yaml"
        sibling_pipeline_path = confine_resolved(
            trainrun_path.with_name(sibling_name), what="trainrun_path"
        )
        # The weights go beside the pipeline sibling; a link there must not lead out either.
        confine_resolved(sibling_pipeline_path.with_suffix(".pt"), what="trainrun_path")

        def _write_pipeline_sibling() -> str:
            """Write the session's live pipeline beside the trainrun, return its ref name."""
            pipeline_dict = session.pipeline_config.to_dict()
            write_staged(
                sibling_pipeline_path,
                lambda staging: yaml.safe_dump(
                    pipeline_dict, staging, sort_keys=False, encoding="utf-8"
                ),
            )
            return sibling_name

        has_live_pipeline = session.has_live_pipeline
        if not has_live_pipeline and not (
            session.trainrun_config is not None and session.trainrun_config.pipeline
        ):
            context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
            context.set_details(
                "Pipeline configuration is required before saving a train run."
            )
            return cuvis_ai_pb2.SaveTrainRunResponse(success=False)

        if session.trainrun_config is not None:
            trainrun_config = session.trainrun_config
            # Make the saved artifact self-contained: whenever the session holds a
            # live pipeline, write it beside the trainrun and (re-)point the
            # reference at that sibling. This covers both the trained-then-saved
            # case (the in-memory config carries no reference) and the
            # restored-then-saved-elsewhere case (its reference is relative to the
            # *source* directory and would not resolve from the new location).
            if has_live_pipeline:
                trainrun_config = trainrun_config.model_copy(
                    update={"pipeline": _write_pipeline_sibling()}
                )
        else:
            trainrun_config = TrainRunConfig(
                name=getattr(session.pipeline, "name", "trainrun"),
                pipeline=_write_pipeline_sibling(),
                data=session.data_config or DataConfig(),
                training=session.training_config or TrainingConfig(),
                loss_nodes=[],
                metric_nodes=[],
                freeze_nodes=[],
                unfreeze_nodes=[],
                output_dir="./outputs",
                tags={},
            )

        def _write_trainrun(staging: BinaryIO) -> None:
            """Dump the trainrun yaml into ``staging``."""
            yaml.dump(
                trainrun_config.to_dict(),
                staging,
                default_flow_style=False,
                sort_keys=False,
                encoding="utf-8",
            )

        # Staged like the weights below: a save into an existing run folder (a
        # recalibration) never leaves a half-written yaml next to a good one.
        write_staged(trainrun_path, _write_trainrun)

        # Weights only on request. The contract of a failed weights save: the
        # trainrun yaml is written and stays written, ``weights_path`` is empty,
        # and the details name the failure and an older ``<stem>.pt`` if one is
        # still there, since every loader picks that sibling up next to the new
        # yaml.
        weights_path = None
        if request.save_weights and session.pipeline is not None:
            # The checkpoint is the pipeline yaml's sibling (`<stem>.pt`), the one
            # place every loader looks: `CuvisPipeline.load_pipeline`, the CLI
            # restore, pipeline discovery and the CUVIS.NEXT pickers all derive the
            # weights path from the *pipeline* yaml, never from the trainrun yaml.
            # A live pipeline always has its sibling written above.
            weights_path_obj = sibling_pipeline_path.with_suffix(".pt")
            try:
                # Save only the state_dict (weights) without pipeline config
                state_dict = {}
                for node in session.pipeline.nodes():
                    if hasattr(node, "state_dict"):
                        state_dict[node.name] = node.state_dict()

                pipeline_meta = getattr(session.pipeline_config, "metadata", None)
                checkpoint = {
                    "state_dict": state_dict,
                    "metadata": {
                        "name": trainrun_config.name,
                        "created": pipeline_meta.created if pipeline_meta else "",
                    },
                }

                # Written to a unique sibling first and moved into place: a failed
                # save never leaves a truncated ``<stem>.pt``, and two saves to one
                # stem cannot clobber each other's staging file.
                write_staged(
                    weights_path_obj, lambda staging: torch.save(checkpoint, staging)
                )
                weights_path = str(weights_path_obj)

            except Exception as exc:
                # The yaml is saved; the client learns from the empty weights_path
                # and the details that the checkpoint did not land.
                older = (
                    f"; an older checkpoint remains at {weights_path_obj}"
                    if weights_path_obj.exists()
                    else ""
                )
                logger.opt(exception=True).warning(
                    f"SaveTrainRun wrote {trainrun_path} but not {weights_path_obj}: {exc}"
                )
                context.set_details(
                    "Train run config saved successfully, but weights save failed: "
                    f"{exc}{older}"
                )

        return cuvis_ai_pb2.SaveTrainRunResponse(
            success=True,
            trainrun_path=str(trainrun_path),
            pipeline_path=str(sibling_pipeline_path) if has_live_pipeline else "",
            weights_path=weights_path,
        )

    @staticmethod
    def parse_trainrun_yaml(trainrun_path: Path) -> tuple[TrainRunConfig, Path]:
        """Parse a trainrun yaml, returning the typed config + resolved pipeline YAML path.

        The trainrun's ``pipeline:`` is a path reference (resolved relative to
        the trainrun file's directory); failing that, the ``<name>_pipeline.yaml``
        sibling convention is used. The orchestrator reads the resolved pipeline
        to learn its plugin set before forwarding the restore request; the child
        rebuilds it against its own ``NodeRegistry`` via :func:`restore_train_run`.
        """
        trainrun_path = confine_resolved(trainrun_path, what="trainrun_path", read=True)
        if not trainrun_path.exists():
            raise FileNotFoundError(f"Train run file not found: {trainrun_path}")

        with trainrun_path.open("r", encoding="utf-8") as f:
            trainrun_dict = yaml.safe_load(f.read())
        if isinstance(trainrun_dict, dict) and "defaults" in trainrun_dict:
            raise ValueError(
                "Train run config contains Hydra defaults; please compose/resolve it first "
                "and pass the resolved YAML/JSON via config_bytes."
            )

        trainrun_config = TrainRunConfig.from_dict(trainrun_dict)

        # Resolve a relative splits_path against the trainrun dir, so a restored
        # trainrun carries an absolute path — parity with the CLI restore path and
        # with the pipeline-reference resolution below.
        if trainrun_config.data is not None:
            # The splits file is a client path: its text is screened before the resolver
            # touches it, and the file it resolves to has to lie inside the roots.
            splits = trainrun_config.data.splits
            if splits is not None and splits.splits_path:
                check_not_remote(splits.splits_path, what="data.splits.splits_path")
            resolved_data = _resolve_splits_path_in_config(
                trainrun_config.data, trainrun_path.parent
            )
            if resolved_data.splits is not None and resolved_data.splits.splits_path:
                confine_resolved(
                    Path(resolved_data.splits.splits_path),
                    what="data.splits.splits_path",
                    read=True,
                )
            if resolved_data is not trainrun_config.data:
                trainrun_config = trainrun_config.model_copy(
                    update={"data": resolved_data}
                )

        if trainrun_config.pipeline is not None:
            # An explicit reference must resolve; a failure surfaces loudly with
            # the tried-paths diagnostic (mirrors the CLI restore path) rather
            # than being masked by the sibling fallback.
            check_not_remote(trainrun_config.pipeline, what="trainrun pipeline")
            return trainrun_config, confine_resolved(
                _resolve_pipeline_reference(
                    trainrun_config.pipeline,
                    trainrun_path.parent,
                    admit=_inside_the_roots,
                ),
                what="trainrun pipeline",
                read=True,
            )

        # No explicit reference: fall back to the ``<name>_pipeline.yaml`` sibling.
        sibling = confine_resolved(
            trainrun_path.with_stem(f"{trainrun_path.stem}_pipeline").with_suffix(
                ".yaml"
            ),
            what="trainrun pipeline",
            read=True,
        )
        if sibling.exists():
            return trainrun_config, sibling
        raise ValueError(
            "Train run config missing pipeline: set 'pipeline:' to a pipeline "
            f"YAML path or place a '{trainrun_path.stem}_pipeline.yaml' sibling."
        )

    @grpc_handler("Failed to restore train run")
    def restore_train_run(
        self,
        request: cuvis_ai_pb2.RestoreTrainRunRequest,
        context: grpc.ServicerContext,
        *,
        target_session_id: str | None = None,
    ) -> cuvis_ai_pb2.RestoreTrainRunResponse:
        """Restore a TrainRunConfig from disk, build its pipeline, attach to a session.

        When ``target_session_id`` is None this creates a new session.
        When provided (as the child runtime does — its session was
        created at ``InitializeSession`` time), the existing session
        is reused and ``set_pipeline`` attaches the freshly-built
        pipeline to it.
        """
        trainrun_path = Path(request.trainrun_path)
        trainrun_config, pipeline_config_path = self.parse_trainrun_yaml(trainrun_path)

        from cuvis_ai_schemas.pipeline import PipelineConfig

        from cuvis_ai_core.pipeline.pipeline import CuvisPipeline

        # Resolve weights override from the request, if any.
        weights_path_from_request: Path | None = None
        if request.HasField("weights_path") and request.weights_path:
            weights_path_from_request = confine_resolved(
                Path(request.weights_path), what="weights_path", read=True
            )
            if not weights_path_from_request.exists():
                raise FileNotFoundError(
                    f"Weights file not found: {weights_path_from_request}"
                )

        # Load the referenced pipeline. Use the target session's NodeRegistry if
        # we have one (so plugin-provided node classes registered via
        # InitializeSession resolve correctly).
        node_registry = None
        if target_session_id is not None:
            node_registry = self.session_manager.get_session(
                target_session_id
            ).node_registry

        # The trainrun's accelerator decides only for "cpu": a client that ran out of GPU
        # memory restores the run there; anything else keeps CUDA when it is available.
        training = trainrun_config.training
        if training is not None and str(training.accelerator).lower() == "cpu":
            device: str | None = "cpu"
        else:
            device = "cuda" if torch.cuda.is_available() else None
        pipeline = CuvisPipeline.load_pipeline(
            config_path=pipeline_config_path,
            weights_path=str(weights_path_from_request)
            if weights_path_from_request
            else None,
            strict_weight_loading=request.strict
            if request.HasField("strict")
            else True,
            device=device,
            node_registry=node_registry,
        )
        pipeline_config = PipelineConfig.load_from_file(pipeline_config_path)

        if target_session_id is None:
            session_id = self.session_manager.create_session(
                pipeline=pipeline,
                data_config=trainrun_config.data,
                training_config=trainrun_config.training,
                trainrun_config=trainrun_config,
            )
            if weights_path_from_request is not None:
                self.session_manager.get_session(session_id).weights_source = str(
                    weights_path_from_request
                )
        else:
            self.session_manager.set_pipeline(
                target_session_id,
                pipeline,
                pipeline_config=pipeline_config,
            )
            session = self.session_manager.get_session(target_session_id)
            session.data_config = trainrun_config.data
            session.training_config = trainrun_config.training
            session.trainrun_config = trainrun_config
            if weights_path_from_request is not None:
                session.weights_source = str(weights_path_from_request)
            session_id = target_session_id

        return cuvis_ai_pb2.RestoreTrainRunResponse(
            session_id=session_id,
            trainrun=trainrun_config.to_proto(),
        )


__all__ = ["TrainRunService"]
