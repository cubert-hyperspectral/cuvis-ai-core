"""Orchestrator-bridge tests.

The bridge is the only dispatch path: every LoadPipeline / Inference
/ Train / RestoreTrainRun call routes through it. The tests below
exercise the injection seams (composer + spawner) and the
in-memory mode used by the rest of the suite.
"""

from __future__ import annotations

import json
import importlib.metadata
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import grpc
import pytest
from cuvis_ai_schemas.grpc.v1 import cuvis_ai_pb2

from cuvis_ai_core.grpc import orchestrator_bridge
from cuvis_ai_core.orchestrator import leases as leases_mod
from cuvis_ai_core.orchestrator.uv_runner import UvRunnerError
from cuvis_ai_core.grpc.orchestrator_bridge import (
    _InMemoryChildHandle,
    _InMemoryContext,
    _InMemoryRpcError,
    _InMemorySpawner,
    _InMemoryStub,
    _noop_composer,
    install_in_memory_orchestrator,
    reset_orchestrator,
)
from cuvis_ai_core.grpc.session_manager import SessionManager


# ---------------------------------------------------------------------------
# Composer + spawner injection seams
# ---------------------------------------------------------------------------


def test_set_composer_overrides_default():
    fake = MagicMock()
    try:
        orchestrator_bridge.set_composer(fake)
        assert orchestrator_bridge.get_composer() is fake
    finally:
        orchestrator_bridge.reset_composer()


def test_reset_composer_restores_default():
    previous = orchestrator_bridge.get_composer()
    try:
        orchestrator_bridge.set_composer(MagicMock())
        orchestrator_bridge.reset_composer()
        assert (
            orchestrator_bridge.get_composer() is orchestrator_bridge._compose_for_child
        )
    finally:
        orchestrator_bridge.set_composer(previous)


def test_set_spawner_overrides_default():
    fake = MagicMock(spec=_InMemorySpawner)
    try:
        orchestrator_bridge.set_spawner(fake)
        assert orchestrator_bridge.get_spawner() is fake
    finally:
        orchestrator_bridge.reset_spawner()


# ---------------------------------------------------------------------------
# detect_core_source: editable cuvis-ai-core (the dev case)
# ---------------------------------------------------------------------------


def test_detect_core_source_for_editable_install_returns_local():
    source = orchestrator_bridge.detect_core_source()
    assert source.kind in ("local", "pypi")
    if source.kind == "local":
        assert Path(source.identity).exists()


# ---------------------------------------------------------------------------
# In-memory mode: install_in_memory_orchestrator()
# ---------------------------------------------------------------------------


def test_install_in_memory_orchestrator_swaps_composer_and_spawner():
    install_in_memory_orchestrator()
    try:
        assert orchestrator_bridge.get_composer() is _noop_composer
        assert isinstance(orchestrator_bridge.get_spawner(), _InMemorySpawner)
    finally:
        reset_orchestrator()


def test_inmemory_spawner_returns_inmemory_child_handle(tmp_path):
    from cuvis_ai_core.orchestrator.spawner import DeclaredPaths

    declared = DeclaredPaths(output_dir=tmp_path / "o", scratch_dir=tmp_path / "s")
    (tmp_path / "o").mkdir()
    (tmp_path / "s").mkdir()
    spawner = _InMemorySpawner()
    handle = spawner.spawn(
        venv_path=tmp_path / "venv",
        cwd=tmp_path,
        declared_paths=declared,
    )
    assert isinstance(handle, _InMemoryChildHandle)
    assert handle.endpoint == "in-memory"
    # Fresh handle is "alive" (returncode None), mirroring the real
    # ChildHandle whose returncode is process.poll() until the child exits.
    assert handle.returncode is None


def test_inmemory_handle_terminate_and_kill_idempotent(tmp_path):
    from cuvis_ai_core.orchestrator.spawner import DeclaredPaths

    declared = DeclaredPaths(output_dir=tmp_path / "o", scratch_dir=tmp_path / "s")
    (tmp_path / "o").mkdir()
    (tmp_path / "s").mkdir()
    spawner = _InMemorySpawner()
    handle = spawner.spawn(
        venv_path=tmp_path / "venv",
        cwd=tmp_path,
        declared_paths=declared,
    )
    assert handle.terminate(grace_s=1.0) == 0
    # After terminate the handle reports a returncode (no longer alive).
    assert handle.returncode == 0
    assert handle.kill() == 0


# ---------------------------------------------------------------------------
# _InMemoryStub: error propagation
# ---------------------------------------------------------------------------


def test_inmemory_stub_propagates_grpc_error_codes():
    """When the servicer sets a non-OK code, the stub raises an RpcError."""
    from cuvis_ai_core.run_runtime.service import RunRuntimeServicer

    servicer = RunRuntimeServicer()
    stub = _InMemoryStub(servicer)
    # InitializeSession with empty session_id sets INVALID_ARGUMENT.
    with pytest.raises(_InMemoryRpcError) as excinfo:
        stub.InitializeSession(cuvis_ai_pb2.InitializeSessionRequest(session_id=""))
    import grpc

    assert excinfo.value.code() is grpc.StatusCode.INVALID_ARGUMENT


def test_inmemory_stub_returns_response_on_success():
    from cuvis_ai_core.run_runtime.service import RunRuntimeServicer

    servicer = RunRuntimeServicer()
    stub = _InMemoryStub(servicer)
    response = stub.HealthCheck(cuvis_ai_pb2.HealthCheckRequest())
    assert response.status == cuvis_ai_pb2.HealthCheckResponse.SERVING_STATUS_SERVING


# ---------------------------------------------------------------------------
# ensure_child_for_session: idempotency (runs through the autouse in-memory mode)
# ---------------------------------------------------------------------------


def _register_resolvable_plugin(sm, sid):
    """Register a plugin into the session catalog and return a pipeline that uses it.

    ``ensure_child_for_session`` resolves a pipeline's plugins against the
    session's client-pushed ``registered_plugins`` (no directory scan), and
    ``plugins:`` is mandatory, so the lifecycle tests below must register the
    manifest first. The in-memory spawner ignores the plugin ``path``; only the
    catalog lookup and coverage check matter here.
    """
    node_class = "tests.fixtures.mock_nodes.MinMaxNormalizer"
    sm.get_session(sid).registered_plugins["test_plugin"] = {
        "name": "test_plugin",
        "path": ".",
        "capabilities": [{"class_name": node_class}],
    }
    return SimpleNamespace(
        plugins=["test_plugin"],
        nodes=[SimpleNamespace(class_name=node_class)],
    )


def test_ensure_child_for_session_is_idempotent():
    sm = SessionManager()
    sid = sm.create_session()
    cfg = _register_resolvable_plugin(sm, sid)

    first = orchestrator_bridge.ensure_child_for_session(sm, sid, cfg)
    second = orchestrator_bridge.ensure_child_for_session(sm, sid, cfg)

    assert first is second
    assert sm.get_session(sid).child_handle is first


def test_ensure_child_respawns_when_child_has_exited():
    """A dead child handle is dropped and replaced, so the session recovers."""
    sm = SessionManager()
    sid = sm.create_session()
    cfg = _register_resolvable_plugin(sm, sid)

    first = orchestrator_bridge.ensure_child_for_session(sm, sid, cfg)
    # Simulate a crash: terminate flips returncode away from None.
    first.terminate()
    assert first.returncode is not None

    second = orchestrator_bridge.ensure_child_for_session(sm, sid, cfg)
    assert second is not first
    assert second.returncode is None
    assert sm.get_session(sid).child_handle is second


def test_ensure_child_records_runtime_base_dir_and_close_removes_it():
    """ensure_child stamps the scratch root; close_session deletes the tree."""
    sm = SessionManager()
    sid = sm.create_session()
    cfg = _register_resolvable_plugin(sm, sid)

    orchestrator_bridge.ensure_child_for_session(sm, sid, cfg)
    base = sm.get_session(sid).runtime_base_dir
    assert base is not None
    assert base.exists()

    sm.close_session(sid)
    assert not base.exists()


# ---------------------------------------------------------------------------
# Lease lifecycle around ensure_child_for_session
# ---------------------------------------------------------------------------


class _LeaseAwareSpawner(_InMemorySpawner):
    """In-memory spawner whose handles expose a live ``.process.pid``.

    ``finalize_lease`` reads ``handle.process.pid`` and refuses a dead
    child, so the handle borrows this test process's own pid. The
    spawner also records the lease phase visible at spawn time — the
    intent lease must already protect the entry before the child exists.
    """

    def __init__(self, lease_root: Path) -> None:
        self.lease_root = lease_root
        self.phases_at_spawn: list[str] = []
        self.handles: list[_InMemoryChildHandle] = []

    def spawn(self, venv_path, *, cwd, declared_paths, request_gpu=False):
        for _path, lease in leases_mod.read_leases(self.lease_root):
            if lease is not None:
                self.phases_at_spawn.append(lease.phase)
        handle = super().spawn(
            venv_path,
            cwd=cwd,
            declared_paths=declared_paths,
            request_gpu=request_gpu,
        )
        handle.process = SimpleNamespace(pid=os.getpid())
        self.handles.append(handle)
        return handle


def _lease_env(tmp_path: Path) -> Path:
    """A marker-bearing fake cache root; the composer returns its entry.

    The bridge gates the whole lease lifecycle on the root marker so the
    plain in-memory composer (dummy path, no cache) skips leases; these
    tests opt in by handing it a composer-shaped root.
    """
    root = tmp_path / "cache"
    venv = root / "digest0000" / ".venv"
    venv.mkdir(parents=True)
    leases_mod.ensure_root_marker(root)
    orchestrator_bridge.set_composer(
        lambda plugins, *, core_source, active_data_module=None: venv
    )
    return root


def test_ensure_child_writes_intent_then_final_lease(tmp_path):
    """Intent lease before the spawn, final child-keyed lease after init."""
    sm = SessionManager()
    sid = sm.create_session()
    cfg = _register_resolvable_plugin(sm, sid)
    root = _lease_env(tmp_path)
    spawner = _LeaseAwareSpawner(root)
    orchestrator_bridge.set_spawner(spawner)

    orchestrator_bridge.ensure_child_for_session(sm, sid, cfg)

    assert spawner.phases_at_spawn == ["intent"]
    ((_path, lease),) = leases_mod.read_leases(root)
    assert lease is not None
    assert lease.phase == "final"
    assert lease.child_pid == os.getpid()
    assert lease.entry_digest == "digest0000"
    session = sm.get_session(sid)
    assert session.lease_cache_root == root
    assert lease.session_root == str(session.runtime_base_dir)
    sm.close_session(sid)


def test_close_session_removes_lease(tmp_path):
    """Session teardown drops the in-use record along with the scratch."""
    sm = SessionManager()
    sid = sm.create_session()
    cfg = _register_resolvable_plugin(sm, sid)
    root = _lease_env(tmp_path)
    orchestrator_bridge.set_spawner(_LeaseAwareSpawner(root))

    orchestrator_bridge.ensure_child_for_session(sm, sid, cfg)
    assert leases_mod.read_leases(root)

    sm.close_session(sid)
    assert leases_mod.read_leases(root) == []


def test_spawn_failure_removes_intent_lease(tmp_path):
    """A failed spawn must not leave an intent lease pinning the entry."""
    sm = SessionManager()
    sid = sm.create_session()
    cfg = _register_resolvable_plugin(sm, sid)
    root = _lease_env(tmp_path)

    class _BoomSpawner(_InMemorySpawner):
        def spawn(self, *args, **kwargs):
            raise RuntimeError("spawn exploded")

    orchestrator_bridge.set_spawner(_BoomSpawner())
    with pytest.raises(RuntimeError, match="spawn exploded"):
        orchestrator_bridge.ensure_child_for_session(sm, sid, cfg)
    assert leases_mod.read_leases(root) == []
    assert sm.get_session(sid).lease_cache_root is None


def test_init_rejection_terminates_child_and_removes_lease(tmp_path, monkeypatch):
    """A rejected InitializeSession stops the child and drops its lease."""
    sm = SessionManager()
    sid = sm.create_session()
    cfg = _register_resolvable_plugin(sm, sid)
    root = _lease_env(tmp_path)
    spawner = _LeaseAwareSpawner(root)
    orchestrator_bridge.set_spawner(spawner)

    def _reject(handle, session_id, session, resolved, declared):
        raise RuntimeError("child rejected InitializeSession")

    monkeypatch.setattr(orchestrator_bridge, "_initialize_child_session", _reject)
    with pytest.raises(RuntimeError, match="rejected"):
        orchestrator_bridge.ensure_child_for_session(sm, sid, cfg)
    assert leases_mod.read_leases(root) == []
    assert sm.get_session(sid).child_handle is None
    # The bridge terminated the spawned child before dropping the lease.
    assert spawner.handles[-1].returncode is not None


def test_lazy_drop_of_dead_child_removes_stale_lease(tmp_path, monkeypatch):
    """Re-spawning over a dead child drops its lease before the new one."""
    sm = SessionManager()
    sid = sm.create_session()
    cfg = _register_resolvable_plugin(sm, sid)
    root = _lease_env(tmp_path)
    spawner = _LeaseAwareSpawner(root)
    orchestrator_bridge.set_spawner(spawner)

    first = orchestrator_bridge.ensure_child_for_session(sm, sid, cfg)
    first.terminate()

    removed: list[str] = []
    real_remove = leases_mod.remove_lease

    def _spying_remove(cache_root, session_id):
        removed.append(session_id)
        real_remove(cache_root, session_id)

    monkeypatch.setattr(orchestrator_bridge.leases, "remove_lease", _spying_remove)
    second = orchestrator_bridge.ensure_child_for_session(sm, sid, cfg)
    assert second is not first
    assert removed == [sid]
    ((_path, lease),) = leases_mod.read_leases(root)
    assert lease is not None
    assert lease.phase == "final"
    sm.close_session(sid)


# ---------------------------------------------------------------------------
# forward_* guards: missing session / missing child / bad request
# ---------------------------------------------------------------------------


def test_forward_load_pipeline_unknown_session_returns_failure():
    sm = SessionManager()
    ctx = _InMemoryContext()
    resp = orchestrator_bridge.forward_load_pipeline(
        sm, cuvis_ai_pb2.LoadPipelineRequest(session_id="nope"), ctx
    )
    assert resp.success is False


def test_forward_load_pipeline_missing_config_bytes_is_invalid_argument():
    sm = SessionManager()
    sid = sm.create_session()
    ctx = _InMemoryContext()
    resp = orchestrator_bridge.forward_load_pipeline(
        sm, cuvis_ai_pb2.LoadPipelineRequest(session_id=sid), ctx
    )
    assert resp.success is False
    assert ctx.code() is grpc.StatusCode.INVALID_ARGUMENT
    assert "config_bytes" in ctx.details()


@pytest.mark.parametrize(
    "bad_bytes",
    [
        b"{not valid json",  # malformed JSON -> JSONDecodeError
        b"[1, 2, 3]",  # JSON array -> non-dict ValueError
        b'"just a string"',  # JSON scalar -> non-dict ValueError
        b'{"unexpected_key": 123}',  # valid JSON object, invalid schema -> pydantic ValidationError (a ValueError)
    ],
)
def test_forward_load_pipeline_malformed_config_bytes_is_invalid_argument(bad_bytes):
    """Non-JSON / non-object / invalid-schema config_bytes -> INVALID_ARGUMENT, not a 500."""
    sm = SessionManager()
    sid = sm.create_session()
    ctx = _InMemoryContext()
    resp = orchestrator_bridge.forward_load_pipeline(
        sm,
        cuvis_ai_pb2.LoadPipelineRequest(
            session_id=sid,
            pipeline=cuvis_ai_pb2.PipelineConfig(config_bytes=bad_bytes),
        ),
        ctx,
    )
    assert resp.success is False
    assert ctx.code() is grpc.StatusCode.INVALID_ARGUMENT
    assert "pipeline config" in ctx.details()


def test_forward_load_pipeline_unregistered_plugin_is_failed_precondition():
    """A pipeline naming a plugin that was never LoadPlugin'd -> FAILED_PRECONDITION.

    Resolution now runs against the session's client-pushed catalog, so a
    pipeline that references an unregistered plugin fails the precondition
    instead of silently scanning a server directory; the message points the
    caller at LoadPlugin.
    """
    sm = SessionManager()
    sid = sm.create_session()
    ctx = _InMemoryContext()
    config_bytes = json.dumps(
        {"plugins": ["ghost"], "nodes": [], "connections": []}
    ).encode("utf-8")
    resp = orchestrator_bridge.forward_load_pipeline(
        sm,
        cuvis_ai_pb2.LoadPipelineRequest(
            session_id=sid,
            pipeline=cuvis_ai_pb2.PipelineConfig(config_bytes=config_bytes),
        ),
        ctx,
    )
    assert resp.success is False
    assert ctx.code() is grpc.StatusCode.FAILED_PRECONDITION
    assert "ghost" in ctx.details()
    assert "LoadPlugin" in ctx.details()


def test_forward_load_pipeline_forwards_data_module(monkeypatch):
    """The ``data_module`` name on the request reaches the env composer."""
    sm = SessionManager()
    sid = sm.create_session()
    ensure = MagicMock()
    monkeypatch.setattr(orchestrator_bridge, "ensure_child_for_session", ensure)

    orchestrator_bridge.forward_load_pipeline(
        sm,
        cuvis_ai_pb2.LoadPipelineRequest(
            session_id=sid,
            pipeline=cuvis_ai_pb2.PipelineConfig(config_bytes=b"{}"),
            data_module="cu3s",
        ),
        _InMemoryContext(),
    )

    assert ensure.call_args.kwargs["data_module"] == "cu3s"


def test_forward_load_pipeline_without_data_module_passes_none(monkeypatch):
    """An unset ``data_module`` (empty proto string) forwards as None, not ''."""
    sm = SessionManager()
    sid = sm.create_session()
    ensure = MagicMock()
    monkeypatch.setattr(orchestrator_bridge, "ensure_child_for_session", ensure)

    orchestrator_bridge.forward_load_pipeline(
        sm,
        cuvis_ai_pb2.LoadPipelineRequest(
            session_id=sid,
            pipeline=cuvis_ai_pb2.PipelineConfig(config_bytes=b"{}"),
        ),
        _InMemoryContext(),
    )

    assert ensure.call_args.kwargs["data_module"] is None


def test_forward_inference_without_child_is_failed_precondition():
    sm = SessionManager()
    sid = sm.create_session()
    ctx = _InMemoryContext()
    orchestrator_bridge.forward_inference(
        sm, cuvis_ai_pb2.InferenceRequest(session_id=sid), ctx
    )
    assert ctx.code() is grpc.StatusCode.FAILED_PRECONDITION
    assert "child runtime" in ctx.details().lower()


def test_forward_train_without_child_yields_empty():
    sm = SessionManager()
    sid = sm.create_session()
    ctx = _InMemoryContext()
    gen = orchestrator_bridge.forward_train(
        sm, cuvis_ai_pb2.TrainRequest(session_id=sid), ctx
    )
    assert list(gen) == []
    assert ctx.code() is grpc.StatusCode.FAILED_PRECONDITION


def test_forward_pipeline_op_without_child_is_failed_precondition():
    sm = SessionManager()
    sid = sm.create_session()
    ctx = _InMemoryContext()
    # Exercises the shared _forward_pipeline_op no-child branch.
    resp = orchestrator_bridge.forward_get_pipeline_inputs(
        sm, cuvis_ai_pb2.GetPipelineInputsRequest(session_id=sid), ctx
    )
    assert ctx.code() is grpc.StatusCode.FAILED_PRECONDITION
    assert resp == cuvis_ai_pb2.GetPipelineInputsResponse()


def test_forward_set_train_run_config_missing_config_bytes_is_invalid_argument():
    sm = SessionManager()
    sid = sm.create_session()
    ctx = _InMemoryContext()
    resp = orchestrator_bridge.forward_set_train_run_config(
        sm, cuvis_ai_pb2.SetTrainRunConfigRequest(session_id=sid), ctx
    )
    assert resp.success is False
    assert ctx.code() is grpc.StatusCode.INVALID_ARGUMENT


# ---------------------------------------------------------------------------
# _initialize_child_session: child rejects the handshake
# ---------------------------------------------------------------------------


def test_initialize_child_session_rejection_terminates_and_raises(tmp_path):
    from cuvis_ai_core.orchestrator.spawner import DeclaredPaths

    handle = MagicMock()
    handle.stub.return_value.InitializeSession.return_value = SimpleNamespace(ok=False)
    session = SimpleNamespace(search_paths=[])
    declared = DeclaredPaths(output_dir=tmp_path, scratch_dir=tmp_path)

    with pytest.raises(RuntimeError, match="rejected InitializeSession"):
        orchestrator_bridge._initialize_child_session(
            handle, "sid-x", session, {}, declared
        )
    handle.terminate.assert_called_once()


# ---------------------------------------------------------------------------
# _propagate_rpc_error / _call_child_with_error_propagation
# ---------------------------------------------------------------------------


def test_propagate_rpc_error_copies_code_and_details():
    ctx = _InMemoryContext()
    err = _InMemoryRpcError(grpc.StatusCode.NOT_FOUND, "missing thing")
    orchestrator_bridge._propagate_rpc_error(err, ctx)
    assert ctx.code() is grpc.StatusCode.NOT_FOUND
    assert ctx.details() == "missing thing"


def test_propagate_rpc_error_defaults_to_unknown_when_code_absent():
    ctx = _InMemoryContext()
    # A bare RpcError has no code()/details() methods → UNKNOWN + str(exc).
    orchestrator_bridge._propagate_rpc_error(grpc.RpcError(), ctx)
    assert ctx.code() is grpc.StatusCode.UNKNOWN


def test_call_child_with_error_propagation_surfaces_rpc_error():
    class _RaisingStub:
        def SomeMethod(self, request):
            raise _InMemoryRpcError(grpc.StatusCode.INTERNAL, "boom")

    # Handle-shaped double: a live child (returncode None) whose stub raises.
    child = SimpleNamespace(stub=_RaisingStub, returncode=None)
    ctx = _InMemoryContext()
    factory = MagicMock(return_value="empty")
    out = orchestrator_bridge._call_child_with_error_propagation(
        child, "SomeMethod", object(), ctx, factory
    )
    assert out == "empty"
    assert ctx.code() is grpc.StatusCode.INTERNAL
    assert ctx.details() == "boom"


# ---------------------------------------------------------------------------
# forward_restore_train_run: cleans up the allocated session on resolver error
# ---------------------------------------------------------------------------


def test_forward_restore_train_run_cleans_up_session_on_resolver_error(
    monkeypatch, tmp_path
):
    sm = SessionManager()
    fake_cfg = SimpleNamespace(pipeline="pl.yaml")
    pl = tmp_path / "pl.yaml"
    pl.write_text(
        "plugins: [needs_this]\nnodes: []\nconnections: []\n", encoding="utf-8"
    )
    monkeypatch.setattr(
        "cuvis_ai_core.grpc.trainrun_service.TrainRunService.parse_trainrun_yaml",
        lambda path: (fake_cfg, pl),
    )
    monkeypatch.setattr(
        orchestrator_bridge,
        "ensure_child_for_session",
        MagicMock(side_effect=ValueError("unresolved plugins")),
    )
    ctx = _InMemoryContext()

    resp = orchestrator_bridge.forward_restore_train_run(
        sm,
        cuvis_ai_pb2.RestoreTrainRunRequest(trainrun_path=str(tmp_path / "tr.yaml")),
        ctx,
    )

    assert ctx.code() is grpc.StatusCode.INVALID_ARGUMENT
    assert resp == cuvis_ai_pb2.RestoreTrainRunResponse()
    # The parent session allocated before the failure was dropped.
    assert sm._sessions == {}


# ---------------------------------------------------------------------------
# get_spawner lazy init + detect_core_source pypi branch
# ---------------------------------------------------------------------------


def test_get_spawner_lazily_constructs_local_spawner():
    from cuvis_ai_core.orchestrator.spawner import LocalChildRuntimeSpawner

    orchestrator_bridge.reset_spawner()
    try:
        assert isinstance(orchestrator_bridge.get_spawner(), LocalChildRuntimeSpawner)
    finally:
        orchestrator_bridge.reset_spawner()


def test_detect_core_source_site_packages_reports_pypi(monkeypatch):
    import cuvis_ai_core

    monkeypatch.setattr(
        cuvis_ai_core,
        "__file__",
        "/opt/venv/lib/site-packages/cuvis_ai_core/__init__.py",
    )
    source = orchestrator_bridge.detect_core_source()
    assert source.kind == "pypi"
    assert "cuvis-ai-core==" in source.identity


def test_detect_core_source_site_packages_preserves_uv_git_pin(monkeypatch):
    import cuvis_ai_core

    monkeypatch.setattr(
        cuvis_ai_core,
        "__file__",
        "/opt/venv/lib/site-packages/cuvis_ai_core/__init__.py",
    )
    direct_url = json.dumps(
        {
            "url": "https://github.com/cubert-hyperspectral/cuvis-ai-core.git",
            "vcs_info": {"vcs": "git", "commit_id": "a" * 40},
        }
    )
    monkeypatch.setattr(
        importlib.metadata,
        "distribution",
        lambda _: SimpleNamespace(read_text=lambda _: direct_url),
    )

    source = orchestrator_bridge.detect_core_source()

    assert source == orchestrator_bridge.CoreSource(
        kind="git",
        identity="https://github.com/cubert-hyperspectral/cuvis-ai-core.git@"
        + "a" * 40,
    )


# ---------------------------------------------------------------------------
# forward_inference / forward_train with an attached (fake) child
# ---------------------------------------------------------------------------


def _attach_fake_child(sm, sid):
    handle = MagicMock()
    handle.returncode = None
    sm.get_session(sid).child_handle = handle
    return handle


def test_forward_inference_unknown_session_returns_empty():
    sm = SessionManager()
    ctx = _InMemoryContext()
    resp = orchestrator_bridge.forward_inference(
        sm, cuvis_ai_pb2.InferenceRequest(session_id="nope"), ctx
    )
    assert resp == cuvis_ai_pb2.InferenceResponse()


def test_forward_inference_forwards_to_child():
    sm = SessionManager()
    sid = sm.create_session()
    ctx = _InMemoryContext()
    handle = _attach_fake_child(sm, sid)
    handle.stub.return_value.Inference.return_value = cuvis_ai_pb2.InferenceResponse()
    resp = orchestrator_bridge.forward_inference(
        sm, cuvis_ai_pb2.InferenceRequest(session_id=sid), ctx
    )
    assert resp == cuvis_ai_pb2.InferenceResponse()
    handle.stub.return_value.Inference.assert_called_once()


def test_forward_profiling_forwards_to_child():
    sm = SessionManager()
    sid = sm.create_session()
    ctx = _InMemoryContext()
    handle = _attach_fake_child(sm, sid)
    handle.stub.return_value.SetProfiling.return_value = (
        cuvis_ai_pb2.SetProfilingResponse(profiling_enabled=True)
    )
    handle.stub.return_value.GetProfilingSummary.return_value = (
        cuvis_ai_pb2.GetProfilingSummaryResponse()
    )

    set_resp = orchestrator_bridge.forward_set_profiling(
        sm, cuvis_ai_pb2.SetProfilingRequest(session_id=sid, enabled=True), ctx
    )
    assert set_resp.profiling_enabled is True
    handle.stub.return_value.SetProfiling.assert_called_once()

    summary_resp = orchestrator_bridge.forward_get_profiling_summary(
        sm, cuvis_ai_pb2.GetProfilingSummaryRequest(session_id=sid), ctx
    )
    assert summary_resp == cuvis_ai_pb2.GetProfilingSummaryResponse()
    handle.stub.return_value.GetProfilingSummary.assert_called_once()


def test_forward_train_unknown_session_yields_empty():
    sm = SessionManager()
    ctx = _InMemoryContext()
    gen = orchestrator_bridge.forward_train(
        sm, cuvis_ai_pb2.TrainRequest(session_id="nope"), ctx
    )
    assert list(gen) == []


def test_forward_train_streams_child_responses():
    sm = SessionManager()
    sid = sm.create_session()
    ctx = _InMemoryContext()
    handle = _attach_fake_child(sm, sid)
    handle.stub.return_value.Train.return_value = iter(
        [cuvis_ai_pb2.TrainResponse(), cuvis_ai_pb2.TrainResponse()]
    )
    out = list(
        orchestrator_bridge.forward_train(
            sm, cuvis_ai_pb2.TrainRequest(session_id=sid), ctx
        )
    )
    assert len(out) == 2


def test_forward_train_propagates_stream_error():
    sm = SessionManager()
    sid = sm.create_session()
    ctx = _InMemoryContext()
    handle = _attach_fake_child(sm, sid)
    handle.stub.return_value.Train.side_effect = _InMemoryRpcError(
        grpc.StatusCode.INTERNAL, "stream blew up"
    )
    out = list(
        orchestrator_bridge.forward_train(
            sm, cuvis_ai_pb2.TrainRequest(session_id=sid), ctx
        )
    )
    assert out == []
    assert ctx.code() is grpc.StatusCode.INTERNAL
    assert ctx.details() == "stream blew up"


def test_forward_train_live_child_status_passes_through_verbatim():
    # A live child's own status must NOT be rewritten by the crash check.
    sm = SessionManager()
    sid = sm.create_session()
    ctx = _InMemoryContext()
    handle = _attach_fake_child(sm, sid)
    handle.stub.return_value.Train.side_effect = _InMemoryRpcError(
        grpc.StatusCode.INVALID_ARGUMENT, "bad trainrun"
    )
    out = list(
        orchestrator_bridge.forward_train(
            sm, cuvis_ai_pb2.TrainRequest(session_id=sid), ctx
        )
    )
    assert out == []
    assert ctx.code() is grpc.StatusCode.INVALID_ARGUMENT
    assert ctx.details() == "bad trainrun"


def test_forward_inference_live_child_error_skips_dead_child_probe(monkeypatch):
    """A live child's business error must not trigger the dead-child probe.

    The probe waits up to a second for the process to be reaped; running
    it on every FAILED_PRECONDITION / INVALID_ARGUMENT from a healthy
    child would stall each such RPC. The gate on UNAVAILABLE keeps the
    probe (and its ``process.wait``) out of the live-child path entirely.
    """

    class _LiveProcess:
        """Popen stand-in whose ``poll`` returns a real ``None`` (child alive)."""

        def __init__(self):
            """Start with no recorded ``wait`` calls."""
            self.wait_calls = 0

        def poll(self):
            """Report the child as still running."""
            return None

        def wait(self, timeout=None):
            """Record the stall the probe would introduce; never expected."""
            self.wait_calls += 1
            return None

    def _must_not_probe(*args, **kwargs):
        """Fail the test if the dead-child probe is entered at all."""
        raise AssertionError("dead_child_details ran for a non-UNAVAILABLE error")

    sm = SessionManager()
    sid = sm.create_session()
    ctx = _InMemoryContext()
    handle = _attach_fake_child(sm, sid)
    process = _LiveProcess()
    handle.process = process
    monkeypatch.setattr(orchestrator_bridge, "dead_child_details", _must_not_probe)
    handle.stub.return_value.Inference.side_effect = _InMemoryRpcError(
        grpc.StatusCode.FAILED_PRECONDITION, "no pipeline is loaded"
    )

    resp = orchestrator_bridge.forward_inference(
        sm, cuvis_ai_pb2.InferenceRequest(session_id=sid), ctx
    )

    assert resp == cuvis_ai_pb2.InferenceResponse()
    assert ctx.code() is grpc.StatusCode.FAILED_PRECONDITION
    assert ctx.details() == "no pipeline is loaded"
    assert process.wait_calls == 0


class _ChildCall:
    """A child call in flight, as ``future()`` on a real channel returns it."""

    def __init__(self, response, *, on_wait=None) -> None:
        self.response = response
        self.on_wait = on_wait
        self.cancelled = False

    def cancel(self) -> bool:
        self.cancelled = True
        return True

    def result(self, timeout=None):
        if self.on_wait is not None:
            self.on_wait()
        if self.cancelled:
            raise grpc.FutureCancelledError()
        return self.response


class _ChannelMethod(grpc.UnaryUnaryMultiCallable):
    """A stub method on a real channel: it can also start a call it can cancel."""

    def __init__(self, call: _ChildCall) -> None:
        self.call = call
        self.timeouts: list[float | None] = []
        self.blocking_calls = 0

    def __call__(self, request, timeout=None, **_kwargs):
        self.blocking_calls += 1
        return self.call.response

    def with_call(self, request, timeout=None, **_kwargs):
        raise AssertionError("the bridge does not use with_call")

    def future(self, request, timeout=None, **_kwargs):
        self.timeouts.append(timeout)
        return self.call


class _ParentContext(_InMemoryContext):
    """The parent's servicer context: the client's deadline and its departure."""

    def __init__(self, *, remaining: float | None = None, ended: bool = False):
        super().__init__()
        self.remaining = remaining
        self.ended = ended

    def time_remaining(self) -> float | None:
        return self.remaining

    def add_callback(self, callback) -> bool:
        # grpc adds no callback once the RPC has ended.
        return False if self.ended else super().add_callback(callback)

    def leave(self) -> None:
        """The client goes away, and grpc runs the termination callbacks."""
        for callback in self.callbacks:
            callback()


def _forward_inference_over_a_channel(ctx, call: _ChildCall) -> tuple:
    sm = SessionManager()
    sid = sm.create_session()
    method = _ChannelMethod(call)
    _attach_fake_child(sm, sid).stub.return_value.Inference = method
    resp = orchestrator_bridge.forward_inference(
        sm, cuvis_ai_pb2.InferenceRequest(session_id=sid), ctx
    )
    return resp, method


def test_forward_inference_gives_the_child_the_time_its_client_has_left():
    ctx = _ParentContext(remaining=2.5)
    answer = cuvis_ai_pb2.InferenceResponse(metrics={"score": 1.0})

    resp, method = _forward_inference_over_a_channel(ctx, _ChildCall(answer))

    assert resp == answer
    assert method.timeouts == [2.5]
    assert method.blocking_calls == 0
    assert ctx.code() is None


@pytest.mark.parametrize(
    "remaining",
    [
        None,
        # What grpcio 1.76 answers for a call without a deadline: the seconds until
        # 2**63 s after the epoch. As a timeout it fails the call at once.
        2.0**63 - 1.8e9,
    ],
)
def test_forward_inference_gives_the_child_no_deadline_when_its_client_set_none(
    remaining,
):
    ctx = _ParentContext(remaining=remaining)
    answer = cuvis_ai_pb2.InferenceResponse(metrics={"score": 1.0})

    resp, method = _forward_inference_over_a_channel(ctx, _ChildCall(answer))

    assert resp == answer
    assert method.timeouts == [None]


def test_forward_inference_cancels_the_child_call_when_its_client_leaves():
    ctx = _ParentContext()
    call = _ChildCall(
        cuvis_ai_pb2.InferenceResponse(metrics={"score": 1.0}), on_wait=ctx.leave
    )

    resp, _ = _forward_inference_over_a_channel(ctx, call)

    assert call.cancelled
    assert resp == cuvis_ai_pb2.InferenceResponse()
    assert ctx.code() is grpc.StatusCode.CANCELLED


def test_forward_inference_cancels_the_child_call_when_its_client_already_left():
    ctx = _ParentContext(ended=True)
    call = _ChildCall(cuvis_ai_pb2.InferenceResponse(metrics={"score": 1.0}))

    resp, _ = _forward_inference_over_a_channel(ctx, call)

    assert call.cancelled
    assert resp == cuvis_ai_pb2.InferenceResponse()
    assert ctx.code() is grpc.StatusCode.CANCELLED


def _make_child_dead(handle, tmp_path, *, exit_code=9):
    """Flip an attached fake child into the 'process exited' state."""
    stderr = tmp_path / "child.stderr.log"
    stderr.write_text("...\nRuntimeError: CUDA out of memory\n", encoding="utf-8")
    handle.process = None  # dead_child_details reads returncode directly
    handle.returncode = exit_code
    handle.stderr_log = stderr
    handle.stdout_log = None
    handle.endpoint = "127.0.0.1:51973"
    return stderr


def _trailers(ctx) -> dict[str, str]:
    """The crash postmortem the parent attached to the finished call."""
    return dict(ctx.trailing_metadata())


def test_forward_train_reports_child_crash_when_child_has_exited(tmp_path):
    sm = SessionManager()
    sid = sm.create_session()
    ctx = _InMemoryContext()
    handle = _attach_fake_child(sm, sid)
    _make_child_dead(handle, tmp_path)
    handle.stub.return_value.Train.side_effect = _InMemoryRpcError(
        grpc.StatusCode.UNAVAILABLE, "failed to connect to all addresses"
    )

    out = list(
        orchestrator_bridge.forward_train(
            sm, cuvis_ai_pb2.TrainRequest(session_id=sid), ctx
        )
    )

    assert out == []
    assert ctx.code() is grpc.StatusCode.INTERNAL
    assert "child runtime exited unexpectedly" in ctx.details()
    assert "exit code 9" in ctx.details()
    assert "CUDA out of memory" in ctx.details()
    # The useless transport text is replaced, not appended to.
    assert "failed to connect" not in ctx.details()


def test_forward_inference_reports_child_crash_when_child_has_exited(tmp_path):
    sm = SessionManager()
    sid = sm.create_session()
    ctx = _InMemoryContext()
    handle = _attach_fake_child(sm, sid)
    _make_child_dead(handle, tmp_path, exit_code=3221226505)
    handle.stub.return_value.Inference.side_effect = _InMemoryRpcError(
        grpc.StatusCode.UNAVAILABLE, "Socket closed"
    )

    resp = orchestrator_bridge.forward_inference(
        sm, cuvis_ai_pb2.InferenceRequest(session_id=sid), ctx
    )

    assert resp == cuvis_ai_pb2.InferenceResponse()
    assert ctx.code() is grpc.StatusCode.INTERNAL
    assert "0xC0000409" in ctx.details()


# ---------------------------------------------------------------------------
# Crash postmortem: the codes that get probed, the preserved logs, and the
# trailing metadata the desktop client reads instead of parsing the message.
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _forget_preserved_sessions():
    """Crash preservation is idempotent per session id via module state."""
    from cuvis_ai_core.orchestrator.crash_logs import reset_for_tests

    reset_for_tests()
    yield
    reset_for_tests()


@pytest.fixture
def crash_store(monkeypatch, tmp_path):
    """Point the crash-log store at a throwaway directory."""
    root = tmp_path / "crashes"
    monkeypatch.setenv("CUVIS_RUNTIME_CRASH_DIR", str(root))
    return root


@pytest.mark.parametrize(
    "code",
    [
        grpc.StatusCode.UNAVAILABLE,
        grpc.StatusCode.UNKNOWN,
        grpc.StatusCode.CANCELLED,
        grpc.StatusCode.INTERNAL,
    ],
)
def test_every_probe_code_from_a_dead_child_reports_the_crash(
    tmp_path, crash_store, code
):
    """A dead child dresses its death up as any of four codes; all are probed."""
    sm = SessionManager()
    sid = sm.create_session()
    ctx = _InMemoryContext()
    handle = _attach_fake_child(sm, sid)
    _make_child_dead(handle, tmp_path)
    handle.stub.return_value.Inference.side_effect = _InMemoryRpcError(
        code, "transport noise"
    )

    orchestrator_bridge.forward_inference(
        sm, cuvis_ai_pb2.InferenceRequest(session_id=sid), ctx
    )

    assert ctx.code() is grpc.StatusCode.INTERNAL
    assert "child runtime exited unexpectedly" in ctx.details()
    assert "transport noise" not in ctx.details()


def test_internal_from_a_live_child_passes_through_without_probing(monkeypatch):
    """INTERNAL is also a business error; a live child's own status survives."""

    class _LiveProcess:
        def __init__(self):
            """Start with no recorded ``wait`` calls."""
            self.wait_calls = 0

        def poll(self):
            """Report the child as still running."""
            return None

        def wait(self, timeout=None):
            """Record the stall a reap wait would introduce."""
            self.wait_calls += 1
            return None

    sm = SessionManager()
    sid = sm.create_session()
    ctx = _InMemoryContext()
    handle = _attach_fake_child(sm, sid)
    process = _LiveProcess()
    handle.process = process
    handle.stub.return_value.Inference.side_effect = _InMemoryRpcError(
        grpc.StatusCode.INTERNAL, "the pipeline raised"
    )

    orchestrator_bridge.forward_inference(
        sm, cuvis_ai_pb2.InferenceRequest(session_id=sid), ctx
    )

    assert ctx.code() is grpc.StatusCode.INTERNAL
    assert ctx.details() == "the pipeline raised"
    # Poll-only for a non-UNAVAILABLE code: no business error pays the wait.
    assert process.wait_calls == 0
    assert _trailers(ctx) == {}


def test_dead_child_preserves_logs_and_sets_trailers(tmp_path, crash_store):
    sm = SessionManager()
    sid = sm.create_session()
    ctx = _InMemoryContext()
    handle = _attach_fake_child(sm, sid)
    _make_child_dead(handle, tmp_path, exit_code=3221226505)
    handle.stub.return_value.Inference.side_effect = _InMemoryRpcError(
        grpc.StatusCode.UNAVAILABLE, "Socket closed"
    )

    orchestrator_bridge.forward_inference(
        sm, cuvis_ai_pb2.InferenceRequest(session_id=sid), ctx
    )

    crash_dir = sm.get_session(sid).crash_log_dir
    assert crash_dir is not None and crash_dir.is_dir()
    assert (crash_dir / "child.stderr.log").exists()
    # The client is told where the evidence went, at failure time.
    assert f"logs preserved at {crash_dir}" in ctx.details()
    assert _trailers(ctx) == {
        orchestrator_bridge.TRAILER_CHILD_EXIT_CODE: "3221226505",
        orchestrator_bridge.TRAILER_CHILD_EXIT_TEXT: "3221226505 (0xC0000409)",
        orchestrator_bridge.TRAILER_CRASH_LOG_DIR: str(crash_dir),
    }


def test_close_session_does_not_preserve_a_second_directory(tmp_path, crash_store):
    """The failing RPC preserved already; teardown must reuse that directory."""
    sm = SessionManager()
    sid = sm.create_session()
    ctx = _InMemoryContext()
    handle = _attach_fake_child(sm, sid)
    _make_child_dead(handle, tmp_path)
    handle.terminate.return_value = 9
    handle.stub.return_value.Inference.side_effect = _InMemoryRpcError(
        grpc.StatusCode.UNAVAILABLE, "Socket closed"
    )

    orchestrator_bridge.forward_inference(
        sm, cuvis_ai_pb2.InferenceRequest(session_id=sid), ctx
    )
    first = sm.get_session(sid).crash_log_dir
    sm.close_session(sid)

    assert first is not None
    assert [p.name for p in crash_store.iterdir()] == [first.name]


def test_forward_train_sets_trailers_after_the_yielded_responses(tmp_path, crash_store):
    """A child that dies mid-stream: responses first, then INTERNAL + trailers."""
    sm = SessionManager()
    sid = sm.create_session()
    ctx = _InMemoryContext()
    handle = _attach_fake_child(sm, sid)
    _make_child_dead(handle, tmp_path)

    def _dies_after_two(_request):
        yield cuvis_ai_pb2.TrainResponse()
        yield cuvis_ai_pb2.TrainResponse()
        raise _InMemoryRpcError(grpc.StatusCode.UNKNOWN, "stream broken")

    handle.stub.return_value.Train.side_effect = _dies_after_two

    out = list(
        orchestrator_bridge.forward_train(
            sm, cuvis_ai_pb2.TrainRequest(session_id=sid), ctx
        )
    )

    assert len(out) == 2
    assert ctx.code() is grpc.StatusCode.INTERNAL
    assert "child runtime exited unexpectedly" in ctx.details()
    trailers = _trailers(ctx)
    assert trailers[orchestrator_bridge.TRAILER_CHILD_EXIT_CODE] == "9"
    assert trailers[orchestrator_bridge.TRAILER_CHILD_EXIT_TEXT] == "9"
    assert trailers[orchestrator_bridge.TRAILER_CRASH_LOG_DIR].endswith(sid)


def test_trailer_keys_are_the_agreed_wire_names():
    """The desktop client reads these three literal names; keep them stable."""
    assert orchestrator_bridge.TRAILER_CHILD_EXIT_CODE == "cuvis-child-exit-code"
    assert orchestrator_bridge.TRAILER_CHILD_EXIT_TEXT == "cuvis-child-exit-text"
    assert orchestrator_bridge.TRAILER_CRASH_LOG_DIR == "cuvis-crash-log-dir"


# ---------------------------------------------------------------------------
# forward_restore_train_run: yaml parse failures, generic failure, success
# ---------------------------------------------------------------------------


def _patch_parse(monkeypatch, result=None, *, raises=None):
    def _parse(path):
        if raises is not None:
            raise raises
        return result

    monkeypatch.setattr(
        "cuvis_ai_core.grpc.trainrun_service.TrainRunService.parse_trainrun_yaml",
        _parse,
    )


def test_forward_restore_train_run_missing_file_is_not_found(monkeypatch, tmp_path):
    sm = SessionManager()
    _patch_parse(monkeypatch, raises=FileNotFoundError("no such trainrun"))
    ctx = _InMemoryContext()
    resp = orchestrator_bridge.forward_restore_train_run(
        sm,
        cuvis_ai_pb2.RestoreTrainRunRequest(trainrun_path=str(tmp_path / "x.yaml")),
        ctx,
    )
    assert ctx.code() is grpc.StatusCode.NOT_FOUND
    assert resp == cuvis_ai_pb2.RestoreTrainRunResponse()


def test_forward_restore_train_run_bad_yaml_is_invalid_argument(monkeypatch, tmp_path):
    sm = SessionManager()
    _patch_parse(monkeypatch, raises=ValueError("hydra defaults not allowed"))
    ctx = _InMemoryContext()
    resp = orchestrator_bridge.forward_restore_train_run(
        sm,
        cuvis_ai_pb2.RestoreTrainRunRequest(trainrun_path=str(tmp_path / "x.yaml")),
        ctx,
    )
    assert ctx.code() is grpc.StatusCode.INVALID_ARGUMENT
    assert resp == cuvis_ai_pb2.RestoreTrainRunResponse()


def test_forward_restore_train_run_compose_failure_is_failed_precondition(
    monkeypatch, tmp_path
):
    """A compose / spawn failure is the server's answer, not a transport fault.

    Surfaced as FAILED_PRECONDITION with the cause, so a client keeps whatever
    it had instead of retrying the same failing compose on a fresh session.
    """
    sm = SessionManager()
    fake_cfg = SimpleNamespace(pipeline="pl.yaml")
    pl = tmp_path / "pl.yaml"
    pl.write_text("plugins: [p]\nnodes: []\nconnections: []\n", encoding="utf-8")
    _patch_parse(monkeypatch, result=(fake_cfg, pl))
    monkeypatch.setattr(
        orchestrator_bridge,
        "ensure_child_for_session",
        MagicMock(side_effect=UvRunnerError("compose failed")),
    )
    ctx = _InMemoryContext()
    resp = orchestrator_bridge.forward_restore_train_run(
        sm,
        cuvis_ai_pb2.RestoreTrainRunRequest(trainrun_path=str(tmp_path / "x.yaml")),
        ctx,
    )
    assert resp == cuvis_ai_pb2.RestoreTrainRunResponse()
    assert ctx.code() is grpc.StatusCode.FAILED_PRECONDITION
    assert "compose failed" in ctx.details()
    # The allocated parent session was dropped before answering.
    assert sm._sessions == {}


def test_forward_restore_train_run_survivor_is_failed_precondition(
    monkeypatch, tmp_path
):
    """An old child that would not stop is the server's answer, shown once; a client
    that retried it as a transport fault would spawn a runtime beside the survivor."""
    from cuvis_ai_core.grpc.session_manager import ChildStillRunning

    sm = SessionManager()
    fake_cfg = SimpleNamespace(pipeline="pl.yaml")
    pl = tmp_path / "pl.yaml"
    pl.write_text("plugins: [p]\nnodes: []\nconnections: []\n", encoding="utf-8")
    _patch_parse(monkeypatch, result=(fake_cfg, pl))
    monkeypatch.setattr(
        orchestrator_bridge,
        "ensure_child_for_session",
        MagicMock(side_effect=ChildStillRunning("previous child could not be stopped")),
    )
    ctx = _InMemoryContext()
    resp = orchestrator_bridge.forward_restore_train_run(
        sm,
        cuvis_ai_pb2.RestoreTrainRunRequest(trainrun_path=str(tmp_path / "x.yaml")),
        ctx,
    )
    assert resp == cuvis_ai_pb2.RestoreTrainRunResponse()
    assert ctx.code() is grpc.StatusCode.FAILED_PRECONDITION
    assert "could not be stopped" in ctx.details()
    assert sm._sessions == {}


def test_forward_restore_train_run_closed_during_load_is_not_found(
    monkeypatch, tmp_path
):
    """A session closed while its child was being prepared answers NOT_FOUND, like
    forward_load_pipeline, so the client replays on a fresh session."""
    sm = SessionManager()
    sid = sm.create_session()
    fake_cfg = SimpleNamespace(pipeline="pl.yaml")
    pl = tmp_path / "pl.yaml"
    pl.write_text("plugins: [p]\nnodes: []\nconnections: []\n", encoding="utf-8")
    _patch_parse(monkeypatch, result=(fake_cfg, pl))
    monkeypatch.setattr(
        orchestrator_bridge,
        "ensure_child_for_session",
        MagicMock(side_effect=orchestrator_bridge.SessionClosedDuringLoad(sid)),
    )
    ctx = _InMemoryContext()
    resp = orchestrator_bridge.forward_restore_train_run(
        sm,
        cuvis_ai_pb2.RestoreTrainRunRequest(
            trainrun_path=str(tmp_path / "x.yaml"), session_id=sid
        ),
        ctx,
    )
    assert resp == cuvis_ai_pb2.RestoreTrainRunResponse()
    assert ctx.code() is grpc.StatusCode.NOT_FOUND


def test_forward_restore_train_run_rechecks_the_session_under_the_lock(
    monkeypatch, tmp_path
):
    """A close that took the caller's session lock first answers NOT_FOUND, not
    INVALID_ARGUMENT: the two forwarding paths agree on the same race."""
    sm = SessionManager()
    sid = sm.create_session()
    fake_cfg = SimpleNamespace(pipeline="pl.yaml")
    pl = tmp_path / "pl.yaml"
    pl.write_text("plugins: [p]\nnodes: []\nconnections: []\n", encoding="utf-8")
    _patch_parse(monkeypatch, result=(fake_cfg, pl))
    ensure = MagicMock(
        side_effect=AssertionError("must not compose for a closed session")
    )
    monkeypatch.setattr(orchestrator_bridge, "ensure_child_for_session", ensure)
    # The close won the lock first: entering the session's lock from the restore
    # finds the session already popped (the lock is re-entrant, so the close runs
    # inline here where another thread would have run it a moment earlier).
    state = sm.get_session(sid)
    real_lock = state.child_lock

    class _ClosedFirst:
        def __enter__(self):
            real_lock.acquire()
            if sm.has_session(sid):
                sm.close_session(sid)
            return self

        def __exit__(self, *exc):
            real_lock.release()
            return False

        def acquire(self, *args, **kwargs):
            return real_lock.acquire(*args, **kwargs)

        def release(self):
            real_lock.release()

    state.child_lock = _ClosedFirst()  # type: ignore[assignment]
    ctx = _InMemoryContext()
    resp = orchestrator_bridge.forward_restore_train_run(
        sm,
        cuvis_ai_pb2.RestoreTrainRunRequest(
            trainrun_path=str(tmp_path / "x.yaml"), session_id=sid
        ),
        ctx,
    )
    assert resp == cuvis_ai_pb2.RestoreTrainRunResponse()
    assert ctx.code() is grpc.StatusCode.NOT_FOUND
    assert not ensure.called
    assert state.child_handle is None


def test_forward_restore_train_run_reraises_unclassified_error(monkeypatch, tmp_path):
    """Anything that is not a compose / spawn failure still surfaces as a bug."""
    sm = SessionManager()
    fake_cfg = SimpleNamespace(pipeline="pl.yaml")
    pl = tmp_path / "pl.yaml"
    pl.write_text("plugins: [p]\nnodes: []\nconnections: []\n", encoding="utf-8")
    _patch_parse(monkeypatch, result=(fake_cfg, pl))
    monkeypatch.setattr(
        orchestrator_bridge,
        "ensure_child_for_session",
        MagicMock(side_effect=KeyError("a bug")),
    )
    ctx = _InMemoryContext()
    with pytest.raises(KeyError, match="a bug"):
        orchestrator_bridge.forward_restore_train_run(
            sm,
            cuvis_ai_pb2.RestoreTrainRunRequest(trainrun_path=str(tmp_path / "x.yaml")),
            ctx,
        )
    # The allocated parent session was dropped before re-raising.
    assert sm._sessions == {}


def test_forward_restore_train_run_fills_parent_session_id(monkeypatch, tmp_path):
    sm = SessionManager()
    fake_cfg = SimpleNamespace(pipeline="pl.yaml")
    pl = tmp_path / "pl.yaml"
    pl.write_text("plugins: [p]\nnodes: []\nconnections: []\n", encoding="utf-8")
    _patch_parse(monkeypatch, result=(fake_cfg, pl))

    def _fake_ensure(session_manager, session_id, pipeline_config, data_module=None):
        handle = MagicMock()
        handle.stub.return_value.RestoreTrainRun.return_value = (
            cuvis_ai_pb2.RestoreTrainRunResponse(session_id="")
        )
        session_manager.get_session(session_id).child_handle = handle
        return handle

    monkeypatch.setattr(orchestrator_bridge, "ensure_child_for_session", _fake_ensure)
    ctx = _InMemoryContext()
    resp = orchestrator_bridge.forward_restore_train_run(
        sm,
        cuvis_ai_pb2.RestoreTrainRunRequest(trainrun_path=str(tmp_path / "x.yaml")),
        ctx,
    )
    # The child returned an empty session id, so the parent's is filled in.
    assert resp.session_id != ""
    assert resp.session_id in sm.list_sessions()


def test_forward_restore_train_run_targets_prepared_session(monkeypatch, tmp_path):
    """request.session_id restores into the caller-prepared session."""
    sm = SessionManager()
    prepared_id = sm.create_session()
    fake_cfg = SimpleNamespace(pipeline="pl.yaml")
    pl = tmp_path / "pl.yaml"
    pl.write_text("plugins: [p]\nnodes: []\nconnections: []\n", encoding="utf-8")
    _patch_parse(monkeypatch, result=(fake_cfg, pl))

    def _fake_ensure(session_manager, session_id, pipeline_config, data_module=None):
        assert session_id == prepared_id  # resolution runs against THIS session
        handle = MagicMock()
        handle.stub.return_value.RestoreTrainRun.return_value = (
            cuvis_ai_pb2.RestoreTrainRunResponse(session_id="")
        )
        session_manager.get_session(session_id).child_handle = handle
        return handle

    monkeypatch.setattr(orchestrator_bridge, "ensure_child_for_session", _fake_ensure)
    ctx = _InMemoryContext()
    resp = orchestrator_bridge.forward_restore_train_run(
        sm,
        cuvis_ai_pb2.RestoreTrainRunRequest(
            trainrun_path=str(tmp_path / "x.yaml"), session_id=prepared_id
        ),
        ctx,
    )
    assert resp.session_id == prepared_id
    # No extra session was allocated for the restore.
    assert sm.list_sessions() == [prepared_id]


def test_forward_restore_train_run_unknown_target_session_is_not_found(
    monkeypatch, tmp_path
):
    sm = SessionManager()
    fake_cfg = SimpleNamespace(pipeline="pl.yaml")
    pl = tmp_path / "pl.yaml"
    pl.write_text("plugins: [p]\nnodes: []\nconnections: []\n", encoding="utf-8")
    _patch_parse(monkeypatch, result=(fake_cfg, pl))
    ctx = _InMemoryContext()
    resp = orchestrator_bridge.forward_restore_train_run(
        sm,
        cuvis_ai_pb2.RestoreTrainRunRequest(
            trainrun_path=str(tmp_path / "x.yaml"), session_id="missing"
        ),
        ctx,
    )
    assert ctx.code() is grpc.StatusCode.NOT_FOUND
    assert resp == cuvis_ai_pb2.RestoreTrainRunResponse()


def test_forward_restore_train_run_keeps_caller_session_on_error(monkeypatch, tmp_path):
    """A failure must not close a session this call did not create."""
    sm = SessionManager()
    prepared_id = sm.create_session()
    fake_cfg = SimpleNamespace(pipeline="pl.yaml")
    pl = tmp_path / "pl.yaml"
    pl.write_text("plugins: [p]\nnodes: []\nconnections: []\n", encoding="utf-8")
    _patch_parse(monkeypatch, result=(fake_cfg, pl))
    monkeypatch.setattr(
        orchestrator_bridge,
        "ensure_child_for_session",
        MagicMock(side_effect=ValueError("unresolved plugins")),
    )
    ctx = _InMemoryContext()
    resp = orchestrator_bridge.forward_restore_train_run(
        sm,
        cuvis_ai_pb2.RestoreTrainRunRequest(
            trainrun_path=str(tmp_path / "x.yaml"), session_id=prepared_id
        ),
        ctx,
    )
    assert ctx.code() is grpc.StatusCode.INVALID_ARGUMENT
    assert resp == cuvis_ai_pb2.RestoreTrainRunResponse()
    # The caller's session survives the failed restore.
    assert sm.list_sessions() == [prepared_id]


# ---------------------------------------------------------------------------
# Pipeline-op wrappers: each no-child wrapper returns FAILED_PRECONDITION
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fn_name, request_cls",
    [
        ("forward_load_pipeline_weights", cuvis_ai_pb2.LoadPipelineWeightsRequest),
        ("forward_save_pipeline", cuvis_ai_pb2.SavePipelineRequest),
        ("forward_save_train_run", cuvis_ai_pb2.SaveTrainRunRequest),
        ("forward_get_pipeline_outputs", cuvis_ai_pb2.GetPipelineOutputsRequest),
        (
            "forward_get_pipeline_visualization",
            cuvis_ai_pb2.GetPipelineVisualizationRequest,
        ),
        ("forward_get_train_status", cuvis_ai_pb2.GetTrainStatusRequest),
        ("forward_set_profiling", cuvis_ai_pb2.SetProfilingRequest),
        ("forward_get_profiling_summary", cuvis_ai_pb2.GetProfilingSummaryRequest),
    ],
)
def test_pipeline_op_wrappers_without_child(fn_name, request_cls):
    sm = SessionManager()
    sid = sm.create_session()
    ctx = _InMemoryContext()
    getattr(orchestrator_bridge, fn_name)(sm, request_cls(session_id=sid), ctx)
    assert ctx.code() is grpc.StatusCode.FAILED_PRECONDITION


# ---------------------------------------------------------------------------
# forward_set_train_run_config: session / child guards + forward
# ---------------------------------------------------------------------------


def test_forward_set_train_run_config_unknown_session_fails():
    sm = SessionManager()
    ctx = _InMemoryContext()
    resp = orchestrator_bridge.forward_set_train_run_config(
        sm, cuvis_ai_pb2.SetTrainRunConfigRequest(session_id="nope"), ctx
    )
    assert resp.success is False


def test_forward_set_train_run_config_without_child_has_tailored_message():
    sm = SessionManager()
    sid = sm.create_session()
    ctx = _InMemoryContext()
    req = cuvis_ai_pb2.SetTrainRunConfigRequest(
        session_id=sid, config=cuvis_ai_pb2.TrainRunConfig(config_bytes=b"{}")
    )
    resp = orchestrator_bridge.forward_set_train_run_config(sm, req, ctx)
    assert resp.success is False
    assert ctx.code() is grpc.StatusCode.FAILED_PRECONDITION
    assert "LoadPipeline" in ctx.details()


def test_forward_set_train_run_config_forwards_to_child():
    sm = SessionManager()
    sid = sm.create_session()
    ctx = _InMemoryContext()
    handle = _attach_fake_child(sm, sid)
    handle.stub.return_value.SetTrainRunConfig.return_value = (
        cuvis_ai_pb2.SetTrainRunConfigResponse(success=True)
    )
    req = cuvis_ai_pb2.SetTrainRunConfigRequest(
        session_id=sid, config=cuvis_ai_pb2.TrainRunConfig(config_bytes=b"{}")
    )
    resp = orchestrator_bridge.forward_set_train_run_config(sm, req, ctx)
    assert resp.success is True


# ---------------------------------------------------------------------------
# _InMemoryRpcError.__str__ + _InMemoryStub method surface
# ---------------------------------------------------------------------------


def test_inmemory_rpc_error_str_includes_code_and_details():
    err = _InMemoryRpcError(grpc.StatusCode.INTERNAL, "kaboom")
    text = str(err)
    assert "code=" in text and "kaboom" in text


def test_inmemory_stub_methods_invoke_servicer():
    """Every _InMemoryStub delegate calls into the servicer (no-session → raises)."""
    from cuvis_ai_core.run_runtime.service import RunRuntimeServicer

    stub = _InMemoryStub(RunRuntimeServicer())
    calls = [
        (
            "LoadPipelineWeights",
            cuvis_ai_pb2.LoadPipelineWeightsRequest(session_id="x"),
        ),
        ("SavePipeline", cuvis_ai_pb2.SavePipelineRequest(session_id="x")),
        ("SaveTrainRun", cuvis_ai_pb2.SaveTrainRunRequest(session_id="x")),
        ("GetTrainStatus", cuvis_ai_pb2.GetTrainStatusRequest(session_id="x")),
        ("Inference", cuvis_ai_pb2.InferenceRequest(session_id="x")),
        (
            "SetTrainRunConfig",
            cuvis_ai_pb2.SetTrainRunConfigRequest(session_id="x"),
        ),
        (
            "RestoreTrainRun",
            cuvis_ai_pb2.RestoreTrainRunRequest(trainrun_path="absent.yaml"),
        ),
        ("SetProfiling", cuvis_ai_pb2.SetProfilingRequest(session_id="x")),
        (
            "GetProfilingSummary",
            cuvis_ai_pb2.GetProfilingSummaryRequest(session_id="x"),
        ),
    ]
    for method_name, request in calls:
        # The point is to execute the delegate body; a non-OK servicer code
        # surfaces as _InMemoryRpcError, which is the expected outcome here.
        try:
            getattr(stub, method_name)(request)
        except _InMemoryRpcError:
            pass


def test_inmemory_stub_lifecycle_methods():
    """Train stream + CloseSession + StopRun in-memory stub paths."""
    from cuvis_ai_core.run_runtime.service import RunRuntimeServicer

    stub = _InMemoryStub(RunRuntimeServicer())

    # Train returns a generator; consuming it runs the wrapping _iter body.
    try:
        list(stub.Train(cuvis_ai_pb2.TrainRequest(session_id="ghost")))
    except _InMemoryRpcError:
        pass

    # CloseSession is idempotent on the servicer → returns a response.
    close_resp = stub.CloseSession(cuvis_ai_pb2.CloseSessionRequest(session_id="ghost"))
    assert close_resp.success is True

    # StopRun signals the servicer's shutdown event and returns ok.
    stop_resp = stub.StopRun(cuvis_ai_pb2.StopRunRequest())
    assert stop_resp.ok is True


# ---------------------------------------------------------------------------
# forward_load_pipeline_weights: the parent resolves a relative weights path
# against its own, current search paths before the child sees the request
# ---------------------------------------------------------------------------


def _forward_weights(sm, sid, ctx, **fields):
    handle = _attach_fake_child(sm, sid)
    stub = handle.stub.return_value
    stub.LoadPipelineWeights.return_value = cuvis_ai_pb2.LoadPipelineWeightsResponse(
        success=True
    )
    request = cuvis_ai_pb2.LoadPipelineWeightsRequest(session_id=sid, **fields)
    resp = orchestrator_bridge.forward_load_pipeline_weights(sm, request, ctx)
    return resp, stub.LoadPipelineWeights.call_args.args[0], request


def test_forward_load_pipeline_weights_resolves_against_the_parents_paths(tmp_path):
    """Search paths set after the child spawned live in the parent only."""
    sm = SessionManager()
    sid = sm.create_session()
    weights = tmp_path / "late" / "model.pt"
    weights.parent.mkdir()
    weights.write_bytes(b"w")
    sm.get_session(sid).search_paths = [str(weights.parent)]

    resp, forwarded, original = _forward_weights(
        sm, sid, _InMemoryContext(), weights_path="model", strict=False
    )

    assert resp.success is True
    assert forwarded.weights_path == str(weights.resolve())
    assert forwarded.strict is False and forwarded.session_id == sid
    assert original.weights_path == "model"


def test_forward_load_pipeline_weights_forwards_a_miss_unchanged():
    """A path the parent cannot resolve reaches the child as sent; its code comes back."""
    sm = SessionManager()
    sid = sm.create_session()
    ctx = _InMemoryContext()
    handle = _attach_fake_child(sm, sid)
    handle.stub.return_value.LoadPipelineWeights.side_effect = _InMemoryRpcError(
        grpc.StatusCode.NOT_FOUND, "Weights file 'missing' not found"
    )
    request = cuvis_ai_pb2.LoadPipelineWeightsRequest(
        session_id=sid, weights_path="missing"
    )

    resp = orchestrator_bridge.forward_load_pipeline_weights(sm, request, ctx)

    assert handle.stub.return_value.LoadPipelineWeights.call_args.args[0] == request
    assert ctx.code() is grpc.StatusCode.NOT_FOUND
    assert resp == cuvis_ai_pb2.LoadPipelineWeightsResponse()


def test_forward_load_pipeline_weights_leaves_a_bytes_request_alone():
    sm = SessionManager()
    sid = sm.create_session()
    _, forwarded, original = _forward_weights(
        sm, sid, _InMemoryContext(), weights_bytes=b"blob"
    )
    assert forwarded == original


# ---------------------------------------------------------------------------
# Eviction scheduling: after the child is up, never on the compose path
# ---------------------------------------------------------------------------


def test_default_composer_composes_without_the_eviction_pass(monkeypatch):
    seen: list[dict] = []
    monkeypatch.setattr(
        orchestrator_bridge,
        "_real_compose_env",
        lambda plugins, **kwargs: seen.append(kwargs) or Path("venv"),
    )
    venv = orchestrator_bridge._compose_for_child(
        {}, core_source="src", active_data_module="dm"
    )
    assert venv == Path("venv")
    assert seen == [{"core_source": "src", "active_data_module": "dm", "evict": False}]


def test_eviction_is_scheduled_after_the_child_handle_is_published(
    tmp_path, monkeypatch
):
    sm = SessionManager()
    sid = sm.create_session()
    cfg = _register_resolvable_plugin(sm, sid)
    root = _lease_env(tmp_path)
    events: list = []

    class _RecordingSpawner(_LeaseAwareSpawner):
        def spawn(self, *args, **kwargs):
            events.append("spawn")
            return super().spawn(*args, **kwargs)

    orchestrator_bridge.set_spawner(_RecordingSpawner(root))
    monkeypatch.setattr(
        orchestrator_bridge,
        "schedule_eviction",
        lambda cache_root: events.append(
            ("evict", cache_root, sm.get_session(sid).child_handle is not None)
        ),
    )
    orchestrator_bridge.ensure_child_for_session(sm, sid, cfg)
    assert events == ["spawn", ("evict", root, True)]
    sm.close_session(sid)


def test_spawn_failure_schedules_no_eviction(tmp_path, monkeypatch):
    sm = SessionManager()
    sid = sm.create_session()
    cfg = _register_resolvable_plugin(sm, sid)
    _lease_env(tmp_path)
    scheduled: list[Path] = []
    monkeypatch.setattr(orchestrator_bridge, "schedule_eviction", scheduled.append)

    class _BoomSpawner(_InMemorySpawner):
        def spawn(self, *args, **kwargs):
            raise RuntimeError("spawn exploded")

    orchestrator_bridge.set_spawner(_BoomSpawner())
    with pytest.raises(RuntimeError, match="spawn exploded"):
        orchestrator_bridge.ensure_child_for_session(sm, sid, cfg)
    assert scheduled == []


def test_a_live_childs_resource_exhausted_reaches_the_client_unchanged():
    """A client may retry an out-of-memory run on the CPU: no crash probe rewrites the code."""
    ctx = _InMemoryContext()
    child = SimpleNamespace(retired_by_parent=False)
    error = _InMemoryRpcError(
        grpc.StatusCode.RESOURCE_EXHAUSTED, "Training failed: CUDA out of memory"
    )
    orchestrator_bridge._propagate_child_failure(child, error, ctx)
    assert ctx.code() is grpc.StatusCode.RESOURCE_EXHAUSTED
    assert ctx.details() == "Training failed: CUDA out of memory"
