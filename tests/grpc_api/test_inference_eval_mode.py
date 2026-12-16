"""An inference request runs the pipeline in evaluation mode, without gradients.

The stage of a forward only selects which nodes run. Layers such as BatchNorm and
dropout follow the module's mode, so the service has to set it, and has to put
back what it found so that a training on the same session is not affected.
"""

from __future__ import annotations

import queue
import threading
import time
from unittest.mock import Mock

import grpc
import pytest
import torch
from torch import nn

from cuvis_ai_core.grpc import helpers
from cuvis_ai_core.grpc.inference_service import (
    InferenceService,
    _modules_in_training_mode,
)
from cuvis_ai_core.grpc.session_manager import SessionManager
from cuvis_ai_core.grpc.training_service import TrainingService
from cuvis_ai_core.grpc.v1 import cuvis_ai_pb2
from tests.grpc_api.test_train_cancellation import (
    _InMemoryContext,
    _make_session,
    _train_request,
)


class _NormBlock(nn.Module):
    """BatchNorm and dropout over two features, with one trainable scale."""

    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.BatchNorm1d(2)
        self.drop = nn.Dropout(p=0.5)
        self.scale = nn.Parameter(torch.ones(2))

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self.drop(self.norm(frames)) * self.scale


class _RecordingPipeline:
    """The least a pipeline needs for the service, recording what a forward sees."""

    def __init__(self, block: _NormBlock, frames: torch.Tensor) -> None:
        self.block = block
        self.torch_layers = nn.ModuleList([block])
        self.frames = frames
        self.fail = False
        self.seen_training: list[bool] | None = None
        self.seen_grad_enabled: bool | None = None

    def move_batch_to_device(self, batch: dict) -> dict:
        return batch

    def forward(self, **_kwargs) -> dict[str, torch.Tensor]:
        self.seen_training = [module.training for module in self.block.modules()]
        self.seen_grad_enabled = torch.is_grad_enabled()
        if self.fail:
            raise RuntimeError("forward failed")
        return {"out": self.block(self.frames)}


class _ScriptedPipeline:
    """A pipeline whose only module is a TorchScript BatchNorm.

    A scripted module keeps its training flag in the compiled module; the forward
    records that flag, which is the one its BatchNorm follows.
    """

    def __init__(self, frames: torch.Tensor) -> None:
        self.norm = torch.jit.script(nn.BatchNorm1d(2))
        self.torch_layers = nn.ModuleList([self.norm])
        self.frames = frames
        self.seen_compiled_training: bool | None = None

    def move_batch_to_device(self, batch: dict) -> dict:
        return batch

    def forward(self, **_kwargs) -> dict[str, torch.Tensor]:
        self.seen_compiled_training = self.norm._c.getattr("training")
        return {"out": self.norm(self.frames)}


class _FrozenPipeline:
    """A pipeline whose only module is a frozen TorchScript BatchNorm.

    ``torch.jit.freeze()`` drops the module's training flag; the module stays in
    evaluation mode for good.
    """

    def __init__(self, frames: torch.Tensor) -> None:
        self.norm = torch.jit.freeze(torch.jit.script(nn.BatchNorm1d(2).eval()))
        self.torch_layers = nn.ModuleList([self.norm])
        self.frames = frames

    def move_batch_to_device(self, batch: dict) -> dict:
        return batch

    def forward(self, **_kwargs) -> dict[str, torch.Tensor]:
        return {"out": self.norm(self.frames)}


def _frames(count: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(7)
    return torch.randn(count, 2, generator=generator) * 3.0 + 5.0


class TestInferenceEvaluationMode:
    def setup_method(self) -> None:
        self.session_manager = SessionManager()
        self.service = InferenceService(self.session_manager)
        self.ctx = Mock()
        self.session_id = self.session_manager.create_session()
        self.block = _NormBlock()
        self.pipeline = _RecordingPipeline(self.block, _frames(4))
        self.session_manager.get_session(self.session_id).pipeline = self.pipeline

    def teardown_method(self) -> None:
        for session_id in list(self.session_manager._sessions.keys()):
            self.session_manager.get_session(session_id).pipeline = None
            self.session_manager.close_session(session_id)

    def _infer(self) -> torch.Tensor:
        response = self.service.inference(
            cuvis_ai_pb2.InferenceRequest(session_id=self.session_id), self.ctx
        )
        with helpers.proto_to_tensor(response.outputs["out"]) as out:
            return out.clone()

    def test_forward_sees_every_module_in_evaluation_mode(self) -> None:
        assert all(module.training for module in self.block.modules())
        self._infer()
        assert self.pipeline.seen_training == [False, False, False]

    def test_forward_runs_without_gradients(self) -> None:
        self._infer()
        assert self.pipeline.seen_grad_enabled is False

    def test_request_leaves_the_buffers_as_they_were(self) -> None:
        before = {name: buf.clone() for name, buf in self.block.named_buffers()}
        self._infer()
        after = dict(self.block.named_buffers())
        assert before.keys() == after.keys()
        for name, value in before.items():
            torch.testing.assert_close(after[name], value)

    def test_output_of_a_frame_does_not_depend_on_the_other_frames(self) -> None:
        frames = _frames(4)
        self.pipeline.frames = frames
        together = self._infer()
        self.pipeline.frames = frames[:1]
        alone = self._infer()
        torch.testing.assert_close(together[:1], alone)

    def test_modes_are_put_back_after_the_request(self) -> None:
        self.block.drop.eval()
        self._infer()
        assert self.block.training is True
        assert self.block.norm.training is True
        assert self.block.drop.training is False
        assert torch.is_grad_enabled() is True

    def test_modes_are_put_back_when_the_forward_raises(self) -> None:
        self.pipeline.fail = True
        self.block.drop.eval()
        self.service.inference(
            cuvis_ai_pb2.InferenceRequest(session_id=self.session_id), self.ctx
        )
        self.ctx.set_code.assert_called_once_with(grpc.StatusCode.INTERNAL)
        assert self.pipeline.seen_training == [False, False, False]
        assert self.block.training is True
        assert self.block.norm.training is True
        assert self.block.drop.training is False
        assert torch.is_grad_enabled() is True

    def test_a_module_in_evaluation_mode_stays_there(self) -> None:
        self.block.eval()
        self._infer()
        assert not any(module.training for module in self.block.modules())

    def test_an_empty_child_slot_and_a_shared_child_are_handled(self) -> None:
        self.block.register_module("unused", None)
        self.block.again = self.block.norm
        listed = _modules_in_training_mode([self.block])
        assert len(listed) == len({id(module) for module in listed}) == 3
        self._infer()
        assert self.pipeline.seen_training == [False, False, False]
        assert all(module.training for module in self.block.modules())

    def test_a_training_after_the_request_still_trains(self) -> None:
        self._infer()
        before = self.block.norm.running_mean.clone()
        self.block(_frames(4)).sum().backward()
        assert self.block.scale.grad is not None
        assert not torch.equal(self.block.norm.running_mean, before)

    def test_a_scripted_submodule_runs_in_evaluation_mode(self) -> None:
        pipeline = _ScriptedPipeline(_frames(4))
        self.session_manager.get_session(self.session_id).pipeline = pipeline
        before = pipeline.norm.running_mean.clone()
        self._infer()
        assert pipeline.seen_compiled_training is False
        torch.testing.assert_close(pipeline.norm.running_mean, before)
        assert pipeline.norm._c.getattr("training") is True
        assert pipeline.norm.training is True

    def test_a_frozen_scripted_submodule_is_left_alone(self) -> None:
        pipeline = _FrozenPipeline(_frames(4))
        self.session_manager.get_session(self.session_id).pipeline = pipeline
        out = self._infer()
        self.ctx.set_code.assert_not_called()
        torch.testing.assert_close(out, pipeline.norm(pipeline.frames))

    def test_overlapping_requests_on_one_session_run_one_after_the_other(self) -> None:
        # Request A leaves before request B is done. Had B's forward run beside A's,
        # A would have put training mode back under it.
        a_in_forward = threading.Event()
        b_in_forward = threading.Event()
        a_done = threading.Event()
        seen: dict[str, bool] = {}
        inner_forward = self.pipeline.forward

        def forward(**kwargs):
            if threading.current_thread().name == "A":
                a_in_forward.set()
                # Long enough for B to reach its forward, if it may run beside A's.
                b_in_forward.wait(timeout=0.5)
            else:
                b_in_forward.set()
                a_done.wait(timeout=10)
                seen["B"] = self.block.norm.training
            return inner_forward(**kwargs)

        def request(name: str) -> None:
            self.service.inference(
                cuvis_ai_pb2.InferenceRequest(session_id=self.session_id), Mock()
            )
            if name == "A":
                a_done.set()

        self.pipeline.forward = forward
        before = self.block.norm.running_mean.clone()
        a = threading.Thread(target=request, args=("A",), name="A")
        b = threading.Thread(target=request, args=("B",), name="B")
        a.start()
        assert a_in_forward.wait(timeout=10)
        b.start()
        a.join(timeout=10)
        b.join(timeout=10)

        assert seen == {"B": False}
        torch.testing.assert_close(self.block.norm.running_mean, before)
        assert all(module.training for module in self.block.modules())

    def test_a_request_whose_client_left_runs_no_forward(self) -> None:
        # The client went away while the request waited for another request's forward.
        self.ctx.is_active.return_value = False

        response = self.service.inference(
            cuvis_ai_pb2.InferenceRequest(session_id=self.session_id), self.ctx
        )

        assert response == cuvis_ai_pb2.InferenceResponse()
        self.ctx.set_code.assert_called_once_with(grpc.StatusCode.CANCELLED)
        assert self.pipeline.seen_training is None
        assert all(module.training for module in self.block.modules())

    def test_a_waiting_request_moves_no_input_to_the_device(self) -> None:
        # Until its turn comes, a request holds no device memory.
        session = self.session_manager.get_session(self.session_id)
        moved = threading.Event()
        inner_move = self.pipeline.move_batch_to_device

        def move(batch: dict) -> dict:
            moved.set()
            return inner_move(batch)

        self.pipeline.move_batch_to_device = move
        request = threading.Thread(target=self._infer)
        session.inference_lock.acquire()
        try:
            request.start()
            assert not moved.wait(timeout=0.2)
        finally:
            session.inference_lock.release()
            request.join(timeout=10)

        assert moved.is_set()
        assert self.pipeline.seen_training == [False, False, False]

    def test_a_waiting_request_gives_up_once_its_client_leaves(self) -> None:
        # The request ahead keeps its turn for as long as its forward takes; a
        # request whose client left meanwhile frees its server worker before that.
        session = self.session_manager.get_session(self.session_id)
        left = threading.Event()
        self.ctx.is_active.side_effect = lambda: not left.is_set()
        answers: queue.Queue = queue.Queue()

        def request() -> None:
            answers.put(
                self.service.inference(
                    cuvis_ai_pb2.InferenceRequest(session_id=self.session_id),
                    self.ctx,
                )
            )

        waiting = threading.Thread(target=request, daemon=True)
        session.inference_lock.acquire()
        try:
            waiting.start()
            waiting.join(timeout=0.2)
            assert waiting.is_alive()
            left.set()
            waiting.join(timeout=5)
            assert not waiting.is_alive()
        finally:
            session.inference_lock.release()

        assert answers.get(timeout=5) == cuvis_ai_pb2.InferenceResponse()
        self.ctx.set_code.assert_called_once_with(grpc.StatusCode.CANCELLED)
        assert self.pipeline.seen_training is None


class TestInferenceDuringTraining:
    """An Inference request is refused while the session's training run is active.

    The run switches module modes itself (Lightning puts the modules in evaluation
    mode for validation), so an inference that switched them as well could hand
    validation back in training mode.
    """

    def setup_method(self) -> None:
        self.session_manager = SessionManager()
        self.service = InferenceService(self.session_manager)
        self.ctx = Mock()
        self.session_id = self.session_manager.create_session()
        self.session = self.session_manager.get_session(self.session_id)
        self.block = _NormBlock()
        self.pipeline = _RecordingPipeline(self.block, _frames(4))
        self.session.pipeline = self.pipeline

    def teardown_method(self) -> None:
        for session_id in list(self.session_manager._sessions.keys()):
            self.session_manager.get_session(session_id).pipeline = None
            self.session_manager.close_session(session_id)

    def _request(self) -> cuvis_ai_pb2.InferenceRequest:
        return cuvis_ai_pb2.InferenceRequest(session_id=self.session_id)

    def _drain_in_thread(self, run) -> threading.Thread:
        drain = threading.Thread(
            target=lambda: list(
                TrainingService._drain_worker(
                    run,
                    queue.Queue(),
                    self.session.stop_event,
                    self.session.training_gate,
                )
            )
        )
        drain.start()
        return drain

    def test_inference_is_refused_while_the_training_run_is_active(self) -> None:
        release = threading.Event()
        started = threading.Event()

        def run() -> None:
            started.set()
            release.wait(timeout=10)

        drain = self._drain_in_thread(run)
        try:
            assert started.wait(timeout=10)
            assert self.session.training_gate.training
            self.block.drop.eval()
            response = self.service.inference(self._request(), self.ctx)
        finally:
            release.set()
            drain.join(timeout=10)

        assert response == cuvis_ai_pb2.InferenceResponse()
        self.ctx.set_code.assert_called_once_with(grpc.StatusCode.FAILED_PRECONDITION)
        assert "training" in self.ctx.set_details.call_args.args[0]
        assert self.pipeline.seen_training is None  # the forward never ran
        assert self.block.training is True
        assert self.block.norm.training is True
        assert self.block.drop.training is False
        assert not self.session.training_gate.training

        ctx = Mock()
        self.service.inference(self._request(), ctx)
        ctx.set_code.assert_not_called()
        assert self.pipeline.seen_training == [False, False, False]

    def test_a_training_run_waits_for_an_inference_in_flight(self) -> None:
        in_forward = threading.Event()
        finish_forward = threading.Event()
        run_started = threading.Event()
        inner_forward = self.pipeline.forward

        def slow_forward(**kwargs):
            in_forward.set()
            finish_forward.wait(timeout=10)
            return inner_forward(**kwargs)

        self.pipeline.forward = slow_forward
        inference = threading.Thread(
            target=self.service.inference, args=(self._request(), self.ctx)
        )
        inference.start()
        assert in_forward.wait(timeout=10)
        drain = self._drain_in_thread(run_started.set)
        try:
            # The run must not start while the inference still holds the modes.
            assert not run_started.wait(timeout=0.3)
            assert self.session.training_gate.training  # new requests are refused
        finally:
            finish_forward.set()
            inference.join(timeout=10)
            drain.join(timeout=10)

        assert run_started.is_set()
        self.ctx.set_code.assert_not_called()
        assert all(module.training for module in self.block.modules())
        assert not self.session.training_gate.training

    def test_a_failed_training_run_opens_the_gate(self) -> None:
        def run() -> None:
            raise RuntimeError("fit failed")

        with pytest.raises(RuntimeError, match="fit failed"):
            list(
                TrainingService._drain_worker(
                    run,
                    queue.Queue(),
                    self.session.stop_event,
                    self.session.training_gate,
                )
            )
        assert not self.session.training_gate.training

    def test_a_worker_that_cannot_start_opens_the_gate(self, monkeypatch) -> None:
        class _NoStart(threading.Thread):
            def start(self) -> None:
                raise RuntimeError("can't start new thread")

        monkeypatch.setattr(threading, "Thread", _NoStart)
        with pytest.raises(RuntimeError, match="can't start new thread"):
            list(
                TrainingService._drain_worker(
                    lambda: None,
                    queue.Queue(),
                    self.session.stop_event,
                    self.session.training_gate,
                )
            )
        assert not self.session.training_gate.training

    def test_a_second_training_run_keeps_the_gate_closed(self) -> None:
        gate = self.session.training_gate
        gate.close_for_training()
        gate.close_for_training()
        gate.open_after_training()  # the first run ends, the second still runs
        try:
            self.service.inference(self._request(), self.ctx)
        finally:
            gate.open_after_training()

        self.ctx.set_code.assert_called_once_with(grpc.StatusCode.FAILED_PRECONDITION)
        assert self.pipeline.seen_training is None
        assert not gate.training

    def test_a_claimed_stream_keeps_the_gate_closed_between_its_runs(self) -> None:
        # A statistical Train stream drains the fit, then the post-fit steps.
        gate = self.session.training_gate
        assert gate.claim_stream()
        try:
            list(
                TrainingService._drain_worker(
                    lambda: None, queue.Queue(), self.session.stop_event, gate
                )
            )
            self.service.inference(self._request(), self.ctx)
            list(
                TrainingService._drain_worker(
                    lambda: None, queue.Queue(), self.session.stop_event, gate
                )
            )
        finally:
            gate.open_after_training()

        self.ctx.set_code.assert_called_once_with(grpc.StatusCode.FAILED_PRECONDITION)
        assert self.pipeline.seen_training is None
        assert not gate.training

    def test_a_stream_is_not_claimed_while_a_worker_holds_the_gate(self) -> None:
        # The worker of a dropped stream may still train; a new stream must wait.
        gate = self.session.training_gate
        gate.close_for_training()
        try:
            assert not gate.claim_stream()
        finally:
            gate.open_after_training()
        assert gate.claim_stream()
        gate.open_after_training()
        assert not gate.training

    def test_a_dropped_stream_keeps_the_gate_closed_until_its_worker_ends(self) -> None:
        gate = self.session.training_gate
        progress: queue.Queue = queue.Queue()
        release = threading.Event()

        def run() -> None:
            progress.put(cuvis_ai_pb2.TrainResponse())
            release.wait(timeout=10)

        assert gate.claim_stream()
        drain = TrainingService._drain_worker(
            run, progress, self.session.stop_event, gate
        )
        next(drain)
        drain.close()  # the client dropped the stream; the worker still runs
        gate.open_after_training()  # the stream's own hold ends with the stream
        assert gate.training

        release.set()
        deadline = time.monotonic() + 10
        while gate.training and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not gate.training


def test_a_second_train_stream_on_the_server_session_is_refused():
    manager = SessionManager()
    session_id, service = _make_session(manager)
    session = manager.get_session(session_id)
    request = _train_request(session_id, cuvis_ai_pb2.TRAINER_TYPE_STATISTICAL)
    first = service.train(request, _InMemoryContext())
    first_response = next(first)

    second_ctx = _InMemoryContext()
    second = list(service.train(request, second_ctx))

    assert second == []
    assert second_ctx._code == grpc.StatusCode.FAILED_PRECONDITION
    assert "already training" in second_ctx._details
    # The refused call leaves nothing behind that could stop the first stream.
    assert second_ctx.callbacks == []
    assert not session.stop_event.is_set()
    assert session.latest_train_response is first_response
    rest = list(first)
    assert rest[-1].status == cuvis_ai_pb2.TRAIN_STATUS_COMPLETE
    assert not session.training_gate.training


def test_the_train_stream_holds_the_gate_from_its_first_response_to_its_last():
    manager = SessionManager()
    session_id, service = _make_session(manager)
    gate = manager.get_session(session_id).training_gate

    held = [
        gate.training
        for _ in service.train(
            _train_request(session_id, cuvis_ai_pb2.TRAINER_TYPE_STATISTICAL),
            _InMemoryContext(),
        )
    ]

    assert held and all(held)
    assert not gate.training


def test_a_train_request_while_a_dropped_streams_worker_runs_is_refused():
    # The client dropped its stream, which set the stop flag, and the worker of that
    # stream still trains. A retry is refused; it is not answered as a cancelled run.
    manager = SessionManager()
    session_id, service = _make_session(manager)
    session = manager.get_session(session_id)
    session.training_gate.close_for_training()  # the worker of the dropped stream
    session.stop_event.set()
    before = session.latest_train_response
    ctx = _InMemoryContext()
    try:
        responses = list(
            service.train(
                _train_request(session_id, cuvis_ai_pb2.TRAINER_TYPE_STATISTICAL), ctx
            )
        )
    finally:
        session.training_gate.open_after_training()

    assert responses == []
    assert ctx._code == grpc.StatusCode.FAILED_PRECONDITION
    assert "already training" in ctx._details
    assert ctx.callbacks == []
    assert session.latest_train_response is before


def test_a_train_request_whose_data_config_cannot_be_read_is_refused():
    manager = SessionManager()
    session_id, service = _make_session(manager)
    session = manager.get_session(session_id)
    request = cuvis_ai_pb2.TrainRequest(
        session_id=session_id,
        trainer_type=cuvis_ai_pb2.TRAINER_TYPE_STATISTICAL,
        data=cuvis_ai_pb2.DataConfig(),  # empty: its params are no JSON
    )
    ctx = _InMemoryContext()

    assert list(service.train(request, ctx)) == []
    for callback in ctx.callbacks:
        callback()  # the call ends

    assert ctx._code == grpc.StatusCode.INVALID_ARGUMENT
    assert not session.stop_event.is_set()
    assert not session.training_gate.training


@pytest.mark.parametrize(
    ("trainer_type", "training_config"),
    [(99, True), (cuvis_ai_pb2.TRAINER_TYPE_GRADIENT, False)],
    ids=["unknown trainer type", "gradient without a training config"],
)
def test_a_train_request_refused_after_its_claim_opens_the_gate(
    trainer_type, training_config
):
    manager = SessionManager()
    session_id, service = _make_session(manager)
    session = manager.get_session(session_id)
    if not training_config:
        session.training_config = None
    ctx = _InMemoryContext()

    assert list(service.train(_train_request(session_id, trainer_type), ctx)) == []

    assert ctx._code == grpc.StatusCode.INVALID_ARGUMENT
    assert not session.training_gate.training


def test_a_drop_as_the_stream_gives_up_the_gate_leaves_the_stop_flag_alone():
    # From the moment the gate opens, a new Train stream may claim it; a client drop
    # that lands then must not stop that stream.
    manager = SessionManager()
    session_id, service = _make_session(manager)
    session = manager.get_session(session_id)
    gate = session.training_gate
    ctx = _InMemoryContext()
    give_up = gate.open_after_training

    def give_up_then_drop() -> None:
        give_up()
        if not gate.training:  # the stream's own hold, not one of its workers'
            for callback in ctx.callbacks:
                callback()

    gate.open_after_training = give_up_then_drop
    responses = list(
        service.train(
            _train_request(session_id, cuvis_ai_pb2.TRAINER_TYPE_STATISTICAL), ctx
        )
    )

    assert responses[-1].status == cuvis_ai_pb2.TRAIN_STATUS_COMPLETE
    assert not session.stop_event.is_set()


def test_a_stream_whose_client_left_while_it_claimed_the_gate_does_not_train():
    # The claim waits for the Inference requests in flight; the client may leave
    # meanwhile, and then the RPC has ended before the callback could be added.
    class _EndedContext(_InMemoryContext):
        def add_callback(self, callback) -> bool:
            return False

    manager = SessionManager()
    session_id, service = _make_session(manager)
    session = manager.get_session(session_id)

    responses = list(
        service.train(
            _train_request(session_id, cuvis_ai_pb2.TRAINER_TYPE_STATISTICAL),
            _EndedContext(),
        )
    )

    assert [r.status for r in responses] == [cuvis_ai_pb2.TRAIN_STATUS_CANCELLED]
    assert session.stop_event.is_set()
    assert not session.training_gate.training
