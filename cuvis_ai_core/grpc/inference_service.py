"""Inference service component."""

from __future__ import annotations

import threading
from collections.abc import Generator, Iterable
from contextlib import ExitStack, contextmanager
from typing import Any

import grpc
import numpy as np
import torch
from loguru import logger

from cuvis_ai_schemas.enums import ExecutionStage

from . import helpers
from .error_handling import (
    get_session_and_pipeline,
    grpc_handler,
)
from .session_manager import SessionManager
from .v1 import cuvis_ai_pb2


def _modules_in_training_mode(
    layers: Iterable[torch.nn.Module],
) -> list[torch.nn.Module]:
    """Every module at or below ``layers`` whose ``training`` flag is set, each once.

    An explicit walk over the child tables instead of ``nn.Module.modules()``: this
    runs before every inference request, and the walk costs a fraction per module.
    A module shared by several parents is visited once, as ``modules()`` does. A
    module without the flag, such as one ``torch.jit.freeze()`` made, is frozen in
    evaluation mode and is not listed.
    """
    found: list[torch.nn.Module] = []
    seen: set[int] = set()
    stack: list[torch.nn.Module | None] = list(layers)
    while stack:
        module = stack.pop()
        if module is None or id(module) in seen:
            continue
        seen.add(id(module))
        if getattr(module, "training", False):
            found.append(module)
        stack.extend(module._modules.values())
    return found


def _set_training_flag(modules: Iterable[torch.nn.Module], training: bool) -> None:
    """Set ``training`` on each module, bypassing ``nn.Module.__setattr__`` where it can.

    That method tests every assignment for parameters, buffers and child modules,
    which makes a plain flag several times as expensive as the walk that found the
    module. For an ordinary module the flag is a plain attribute, so the plain setter
    does the same. A TorchScript module keeps its flag in its compiled module, which
    only its own ``__setattr__`` reaches, and a scripted BatchNorm reads it there.
    The walk lists every module, so each one gets its flag here; none is set through
    its parent.
    """
    for module in modules:
        if isinstance(module, torch.jit.ScriptModule):
            module.training = training
        else:
            object.__setattr__(module, "training", training)


# How long a waiting Inference request holds back before it looks at its client again.
_TURN_STEP_S = 0.05


def _take_turn(lock: threading.Lock, context: grpc.ServicerContext) -> bool:
    """Take ``lock`` for a request whose client is still there.

    The request waits in short steps and looks at its client between them, so one
    whose client left frees its server worker without waiting for the requests
    ahead of it. Returns ``False``, without the lock, once the client has gone.
    """
    is_active = getattr(context, "is_active", None)
    if not callable(is_active):
        lock.acquire()
        return True
    while is_active():
        if lock.acquire(timeout=_TURN_STEP_S):
            if is_active():
                return True
            lock.release()
            return False
    return False


@contextmanager
def _evaluation_mode(pipeline: Any) -> Generator[None, None, None]:
    """Run the body with the pipeline in evaluation mode and without gradients.

    The stage of a forward only selects which nodes run. Layers such as BatchNorm
    and dropout follow the mode of their module, so an inference has to set it.
    The modules that were in training mode get it back afterwards, also when the
    body raises, so a training that follows on the same session finds the pipeline
    as it left it. The flags are set directly: a ``train()`` override of a module
    is not called.
    """
    switched = _modules_in_training_mode(pipeline.torch_layers)
    _set_training_flag(switched, False)
    try:
        with torch.no_grad():
            yield
    finally:
        _set_training_flag(switched, True)


class InferenceService:
    """Inference operations for CUVIS.AI."""

    def __init__(self, session_manager: SessionManager) -> None:
        self.session_manager = session_manager

    @grpc_handler("Inference failed")
    def inference(
        self,
        request: cuvis_ai_pb2.InferenceRequest,
        context: grpc.ServicerContext,
    ) -> cuvis_ai_pb2.InferenceResponse:
        """Run a forward pass for the requested session.

        The forward runs in evaluation mode and without gradients; the module
        modes of the pipeline are as before when the call returns. Requests on one
        server session run one after the other, from reading their inputs to building
        their outputs, so one request never puts the modes back under another's
        forward; a request whose client left while it waited answers ``CANCELLED``
        and runs no forward. While a Train stream of the server session runs, the
        request is refused with ``FAILED_PRECONDITION``: the training switches the
        modes itself, and an inference that switched them too could leave validation
        in training mode.
        """
        resolved = get_session_and_pipeline(
            self.session_manager, request.session_id, context
        )
        if resolved is None:
            return cuvis_ai_pb2.InferenceResponse()
        session, pipeline = resolved

        with ExitStack() as stack:
            # Entered first, so it is left last: a training run that starts now
            # waits until this request has put every mode back.
            if not stack.enter_context(session.training_gate.inference()):
                context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                context.set_details(
                    f"Server session {request.session_id} is training; send the "
                    "Inference request after the Train stream has ended."
                )
                return cuvis_ai_pb2.InferenceResponse()
            # Held from before the inputs are read until the mappings are released,
            # so a request that waits for its turn holds no device memory yet. A
            # request whose client left while it waited is not run.
            if not _take_turn(session.inference_lock, context):
                context.set_code(grpc.StatusCode.CANCELLED)
                context.set_details(
                    "The client canceled the Inference request before its forward ran."
                )
                return cuvis_ai_pb2.InferenceResponse()
            stack.callback(session.inference_lock.release)
            # copy_tensors=False yields zero-copy views into the input buffers; the
            # cube may be a read-only shared-memory mapping held open by `stack`.
            # Inputs are read-only: nodes must not mutate them in place, and no view
            # may outlive this block, where the SHM mappings are released.
            batch = self._parse_input_batch(
                request.inputs,
                copy_tensors=False,
                stack=stack,
            )
            # Move to the pipeline device, then register clear() on the post-move
            # dict so the batch's tensor refs drop before the SHM mappings close.
            # This must run after the reassignment: on a CPU pipeline `.to('cpu')`
            # returns the same objects, so clearing the original dict would leave
            # them referenced and `owner.close()` would hit BufferError and leak.
            batch = self._move_batch_to_pipeline_device(batch, pipeline)
            stack.callback(batch.clear)

            # With an explicit output filter, ports the client did not ask for
            # are released during the forward; without one every port is kept.
            output_specs = set(request.output_specs)
            with _evaluation_mode(pipeline):
                outputs = pipeline.forward(
                    batch=batch,
                    stage=ExecutionStage.INFERENCE,
                    free_consumed_ports=bool(output_specs),
                    keep_ports=self._keep_ports_for(output_specs),
                )

            available = [self._format_output_key(k) for k in outputs]
            logger.info(
                f"Inference produced {len(available)} pipeline outputs "
                f"{sorted(available)}; requested output_specs="
                f"{sorted(output_specs) or '[] (all)'}"
            )

            tensor_outputs, metrics, dropped = self._build_outputs(
                outputs, output_specs
            )

            # A specifically requested, array-like output that failed to serialize
            # is a real error. Fail loudly instead of silently substituting unrelated
            # outputs under an OK status.
            if dropped:
                msg = (
                    f"Requested output(s) {sorted(dropped)} could not be serialized "
                    f"(unsupported dtype or value). Available: {sorted(available)}."
                )
                logger.error(msg)
                context.set_code(grpc.StatusCode.INTERNAL)
                context.set_details(msg)
                return cuvis_ai_pb2.InferenceResponse()

            if available and not tensor_outputs and not metrics:
                logger.warning(
                    f"No serializable outputs for session {request.session_id}; "
                    f"returning an empty response. Available: {sorted(available)}"
                )

            return cuvis_ai_pb2.InferenceResponse(
                outputs=tensor_outputs, metrics=metrics
            )

    def _build_outputs(
        self,
        outputs: dict[Any, Any],
        specs: set[str],
    ) -> tuple[dict[str, cuvis_ai_pb2.Tensor], dict[str, float], list[str]]:
        """Filter and serialize pipeline outputs into the response maps.

        Applies ``output_specs`` filtering, routes scalars to ``metrics``, and
        serializes the rest to tensors. Outputs that cannot be serialized
        (non-tensor metadata, artifacts, unsupported dtypes) are skipped with a
        warning rather than failing the whole response. An empty ``specs`` set
        means "return everything serializable".

        Returns a third value, ``dropped``: the names of *explicitly requested*
        outputs that were array-like (tensor/ndarray) but failed to serialize.
        Those are real errors the caller must surface, not silently mask — unlike
        non-array metadata (dicts, custom objects), which is expected to be
        unserializable and is simply skipped.
        """
        tensor_outputs: dict[str, cuvis_ai_pb2.Tensor] = {}
        metrics: dict[str, float] = {}
        dropped: list[str] = []

        for raw_key, value in outputs.items():
            output_name = self._format_output_key(raw_key)
            if not self._should_return(output_name, specs):
                logger.debug(f"Skipping output {output_name!r}: not in output_specs")
                continue

            # Metrics: plain scalars
            if isinstance(value, (int, float, np.number)) and not isinstance(
                value, bool
            ):
                metrics[output_name] = float(value)
                continue

            try:
                tensor = self._to_tensor(value)
                tensor_outputs[output_name] = helpers.tensor_to_proto(tensor)
            except Exception as exc:
                # Non-serializable outputs (artifacts/custom objects/metadata)
                # are dropped — but loudly, so an empty response is never a
                # silent mystery.
                logger.warning(
                    f"Dropping output {output_name!r} "
                    f"(type={type(value).__name__}): {exc}"
                )
                # An array-like output (tensor/ndarray) that failed to serialize is
                # a real error when the client explicitly requested it; record it so
                # inference() can fail loudly instead of substituting unrelated
                # outputs. Non-array metadata stays a silent skip.
                if specs and isinstance(value, (torch.Tensor, np.ndarray)):
                    dropped.append(output_name)

        return tensor_outputs, metrics, dropped

    def _parse_input_batch(
        self,
        inputs: cuvis_ai_pb2.InputBatch,
        copy_tensors: bool = True,
        stack: ExitStack | None = None,
    ) -> dict[str, Any]:
        """Convert InputBatch proto to dict for CuvisPipeline.

        Converts proto messages to Python types. The pipeline determines
        which inputs are required and validates shapes/types.
        """
        batch: dict[str, Any] = {}

        def parse_tensor(tensor_proto: cuvis_ai_pb2.Tensor) -> torch.Tensor:
            """Decode one proto: on ``stack`` per ``copy_tensors``, else as a copy."""
            if stack is not None:
                return stack.enter_context(
                    helpers.proto_to_tensor(tensor_proto, copy=copy_tensors)
                )
            with helpers.proto_to_tensor(tensor_proto, copy=True) as t:
                return t

        # Parse tensor inputs (if provided)
        for field in ("cube", "wavelengths", "mask", "rgb_image"):
            if inputs.HasField(field):
                batch[field] = parse_tensor(getattr(inputs, field))

        # Index tensors: an empty tensor counts as "not provided".
        for field in ("frame_id", "mesu_index"):
            if inputs.HasField(field):
                tensor = parse_tensor(getattr(inputs, field))
                if tensor.numel() > 0:
                    batch[field] = tensor

        # Parse structured inputs (if provided)
        if inputs.HasField("bboxes"):
            batch["bboxes"] = self._parse_bounding_boxes(inputs.bboxes)

        if inputs.HasField("points"):
            batch["points"] = self._parse_points(inputs.points)

        if inputs.text_prompt:
            batch["text_prompt"] = inputs.text_prompt

        # Parse extra tensor inputs (node-specific dynamic inputs).
        for key, tensor_proto in inputs.extra_inputs.items():
            batch[key] = parse_tensor(tensor_proto)

        return batch

    def _move_batch_to_pipeline_device(
        self,
        batch: dict[str, Any],
        pipeline,
    ) -> dict[str, Any]:
        """Move tensor inputs to the same device as the pipeline.

        This mirrors the Python API pattern where the pipeline is moved to a device
        (e.g., via ``pipeline.to('cuda')``) and dataloader batches are produced on
        that device. Here, gRPC deserialization always yields CPU tensors, so we
        align them with the pipeline device before forwarding.
        """
        if pipeline is None:
            return batch

        return pipeline.move_batch_to_device(batch)

    def _parse_bounding_boxes(
        self, bboxes_proto: cuvis_ai_pb2.BoundingBoxes
    ) -> list[dict]:
        """Parse bounding boxes from proto into dictionaries."""
        parsed_boxes: list[dict] = []
        for box in bboxes_proto.boxes:
            parsed = {
                "element_id": box.element_id,
                "x_min": box.x_min,
                "y_min": box.y_min,
                "x_max": box.x_max,
                "y_max": box.y_max,
            }
            if box.HasField("object_id"):
                parsed["object_id"] = box.object_id
            parsed_boxes.append(parsed)
        return parsed_boxes

    def _parse_points(self, points_proto: cuvis_ai_pb2.Points) -> list[dict]:
        """Parse points from proto into dictionaries."""
        return [
            {
                "element_id": point.element_id,
                "x": point.x,
                "y": point.y,
                "type": (
                    "neutral"
                    if point.type == cuvis_ai_pb2.POINT_TYPE_UNSPECIFIED
                    else helpers.point_type_to_string(point.type).lower()
                ),
            }
            for point in points_proto.points
        ]

    def _format_output_key(self, key: Any) -> str:
        """Normalize pipeline output keys (tuple -> 'node.port')."""
        if isinstance(key, tuple) and len(key) == 2:
            node_name, port = key
            return f"{node_name}.{port}"
        return str(key)

    def _should_return(self, output_name: str, specs: set[str]) -> bool:
        """True when ``specs`` is empty or names ``output_name`` or its bare port."""
        if not specs:
            return True
        port_name = output_name.split(".", maxsplit=1)[-1]
        return output_name in specs or port_name in specs

    @staticmethod
    def _keep_ports_for(specs: set[str]) -> set[tuple[str, str] | str]:
        """Translate ``output_specs`` into ``forward(keep_ports=...)`` entries.

        Mirrors :meth:`_should_return`: ``node.port`` names one port exactly,
        a bare ``port`` keeps that port on every node.
        """
        keep: set[tuple[str, str] | str] = set()
        for spec in specs:
            node_name, sep, port_name = spec.partition(".")
            keep.add((node_name, port_name) if sep else spec)
        return keep

    def _to_tensor(self, value: Any) -> torch.Tensor:
        """Coerce supported outputs to torch.Tensor."""
        if isinstance(value, torch.Tensor):
            return value
        if isinstance(value, np.ndarray):
            return torch.from_numpy(value)
        if isinstance(value, Iterable):
            return torch.tensor(list(value))
        # Last resort for scalars (avoid bool/metric routing)
        return torch.tensor(value)


__all__ = ["InferenceService"]
