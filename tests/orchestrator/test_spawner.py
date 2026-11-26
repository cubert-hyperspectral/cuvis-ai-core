"""Spawner unit tests.

The full happy-path tests boot a real child runtime via
``python -m cuvis_ai_core.run_runtime``; they only need the parent's
own python (the child's venv is mocked by reusing the same
interpreter). Tests run in seconds because the runtime does no work
until ``InitializeSession`` is called.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import grpc
import pytest
from cuvis_ai_schemas.grpc.v1 import cuvis_ai_pb2

from cuvis_ai_core.orchestrator.spawner import (
    _CRASH_STDERR_SCAN_BYTES,
    _CRASH_STDERR_TAIL_CHARS,
    _DEAD_CHILD_REAP_ENV,
    _DEAD_CHILD_REAP_SECONDS,
    ChildHandle,
    DeclaredPaths,
    LocalChildRuntimeSpawner,
    SpawnError,
    _prepend_path,
    _read_stderr_log,
    _timeout_from_env,
    dead_child_details,
    extract_crash_summary,
    format_exit_code,
)


@pytest.fixture(autouse=True)
def _use_real_spawner():
    """Override the suite-wide in-memory orchestrator: this file tests the real spawner."""
    from cuvis_ai_core.grpc import orchestrator_bridge

    orchestrator_bridge.reset_orchestrator()
    yield
    orchestrator_bridge.install_in_memory_orchestrator()


# ---------------------------------------------------------------------------
# Pure helper tests
# ---------------------------------------------------------------------------


def test_prepend_path_empty_pathenv_returns_new_entry_only():
    assert _prepend_path("", "/new") == "/new"


def test_prepend_path_prepends_with_os_sep(monkeypatch):
    out = _prepend_path("/old1" + os.pathsep + "/old2", "/new")
    parts = out.split(os.pathsep)
    assert parts[0] == "/new"
    assert "/old1" in parts and "/old2" in parts


def test_declared_paths_is_immutable():
    p = DeclaredPaths(output_dir=Path("/o"), scratch_dir=Path("/s"))
    with pytest.raises(Exception):
        p.output_dir = Path("/x")  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Full subprocess spawn (uses parent's python; the child venv is mocked
# by symlinking / fake-tree because real compose_env is unit-tested
# separately).
# ---------------------------------------------------------------------------


def _find_active_venv() -> Path:
    """Return the venv that owns ``sys.executable``.

    ``compose_env`` would normally produce this path, but for fast
    unit tests we use the parent's own venv: it has ``cuvis_ai_core``
    editable-installed so the child can ``import cuvis_ai_core.run_runtime``
    without any composer / uv overhead. The spawner is given the real
    venv directory, hits ``venv_python`` for the launch path, and
    boots a normal child process.
    """
    if sys.platform == "win32":
        # Scripts/python.exe → parent dir Scripts → venv root
        return Path(sys.executable).parent.parent
    # bin/python → parent dir bin → venv root
    return Path(sys.executable).parent.parent


@pytest.fixture
def fake_venv() -> Path:
    return _find_active_venv()


@pytest.fixture
def declared_paths(tmp_path: Path) -> DeclaredPaths:
    out = tmp_path / "out"
    scratch = tmp_path / "scratch"
    out.mkdir()
    scratch.mkdir()
    return DeclaredPaths(output_dir=out, scratch_dir=scratch)


def test_spawn_rejects_missing_venv_python(tmp_path: Path, declared_paths):
    spawner = LocalChildRuntimeSpawner()
    with pytest.raises(SpawnError, match="no python"):
        spawner.spawn(
            tmp_path / "does_not_exist",
            cwd=declared_paths.output_dir,
            declared_paths=declared_paths,
        )


def test_spawn_boots_child_and_health_checks_ok(fake_venv: Path, declared_paths):
    spawner = LocalChildRuntimeSpawner()
    handle = spawner.spawn(
        fake_venv,
        cwd=declared_paths.output_dir,
        declared_paths=declared_paths,
    )
    try:
        response = handle.stub().HealthCheck(
            cuvis_ai_pb2.HealthCheckRequest(), timeout=5.0
        )
        assert (
            response.status == cuvis_ai_pb2.HealthCheckResponse.SERVING_STATUS_SERVING
        )
        assert handle.endpoint.startswith("127.0.0.1:")
        assert handle.process.poll() is None
    finally:
        handle.terminate(grace_s=2.0)
    # After terminate, the process has exited.
    assert handle.process.poll() is not None


def test_spawned_child_answers_only_its_parent(fake_venv: Path, declared_paths):
    """The child checks a per-spawn token; another local process without it is refused."""
    handle = LocalChildRuntimeSpawner().spawn(
        fake_venv,
        cwd=declared_paths.output_dir,
        declared_paths=declared_paths,
    )
    stranger = ChildHandle(endpoint=handle.endpoint, process=handle.process)
    try:
        assert handle.token
        with pytest.raises(grpc.RpcError) as refused:
            stranger.stub().HealthCheck(cuvis_ai_pb2.HealthCheckRequest(), timeout=5.0)
        assert refused.value.code() == grpc.StatusCode.UNAUTHENTICATED

        response = handle.stub().HealthCheck(
            cuvis_ai_pb2.HealthCheckRequest(), timeout=5.0
        )
        assert (
            response.status == cuvis_ai_pb2.HealthCheckResponse.SERVING_STATUS_SERVING
        )
    finally:
        stranger._close_channel()
        handle.terminate(grace_s=2.0)


def test_child_env_carries_its_own_token_and_never_the_servers(
    fake_venv: Path, declared_paths, monkeypatch
):
    monkeypatch.setenv("CUVIS_GRPC_TOKEN", "server-token")
    monkeypatch.setenv("CUVIS_RUNTIME_TOKEN", "stale-token-from-somewhere")

    env = LocalChildRuntimeSpawner()._build_child_env(
        venv_path=fake_venv,
        declared_paths=declared_paths,
        request_gpu=False,
        runtime_token="child-token",
    )

    assert "CUVIS_GRPC_TOKEN" not in env
    assert env["CUVIS_RUNTIME_TOKEN"] == "child-token"


def test_child_env_keeps_the_allowed_roots(
    fake_venv: Path, declared_paths, monkeypatch
):
    # The child checks the trainrun files it reads against the same roots as the server.
    monkeypatch.setenv("CUVIS_ALLOWED_ROOTS", "/data/runs")

    env = LocalChildRuntimeSpawner()._build_child_env(
        venv_path=fake_venv,
        declared_paths=declared_paths,
        request_gpu=False,
        runtime_token="child-token",
    )

    assert env["CUVIS_ALLOWED_ROOTS"] == "/data/runs"


def test_spawn_curates_env_no_secret_passthrough(
    fake_venv: Path, declared_paths, monkeypatch
):
    """SSH agent / cloud tokens must NOT be inherited by the child."""
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "should-not-leak")
    monkeypatch.setenv("GITHUB_TOKEN", "also-should-not-leak")
    monkeypatch.setenv("SSH_AUTH_SOCK", "/tmp/agent.sock")

    spawner = LocalChildRuntimeSpawner()
    env = spawner._build_child_env(
        venv_path=fake_venv,
        declared_paths=declared_paths,
        request_gpu=False,
    )
    assert "AWS_SECRET_ACCESS_KEY" not in env
    assert "GITHUB_TOKEN" not in env
    assert "SSH_AUTH_SOCK" not in env
    # HOME is faked into output_dir / .home
    assert env["HOME"] == str(declared_paths.output_dir / ".home")
    assert env["TEMP"] == str(declared_paths.scratch_dir)
    # PYTHONPATH must not be set — uv handles .pth files via the venv.
    assert "PYTHONPATH" not in env
    # PATH is prepended with the venv's bin/Scripts directory.
    first_path = env["PATH"].split(os.pathsep)[0]
    assert "Scripts" in first_path or "bin" in first_path


def test_spawn_gpu_flag_passes_cuda_vars_through(
    fake_venv: Path, declared_paths, monkeypatch
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    spawner = LocalChildRuntimeSpawner()
    env = spawner._build_child_env(
        venv_path=fake_venv,
        declared_paths=declared_paths,
        request_gpu=True,
    )
    assert env.get("CUDA_VISIBLE_DEVICES") == "0,1"


def test_spawn_keeps_ld_library_path_without_gpu(
    fake_venv: Path, declared_paths, monkeypatch
):
    """LD_LIBRARY_PATH must survive curation even when GPU is not requested.

    It is the dynamic-linker search path the child interpreter may need to
    start; dropping it made the child exit 127 before Python ran.
    """
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/python/lib")
    spawner = LocalChildRuntimeSpawner()
    env = spawner._build_child_env(
        venv_path=fake_venv,
        declared_paths=declared_paths,
        request_gpu=False,
    )
    assert env.get("LD_LIBRARY_PATH") == "/opt/python/lib"


def test_spawn_terminate_returns_returncode(fake_venv: Path, declared_paths):
    spawner = LocalChildRuntimeSpawner()
    handle = spawner.spawn(
        fake_venv,
        cwd=declared_paths.output_dir,
        declared_paths=declared_paths,
    )
    rc = handle.terminate(grace_s=2.0)
    assert rc is not None
    assert handle.returncode == rc


def test_spawn_endpoint_polling_surfaces_child_death(
    tmp_path: Path, declared_paths, monkeypatch
):
    """A child that dies before writing the endpoint produces a clear SpawnError."""
    # Tighten the endpoint-poll timeout so the test runs quickly when the
    # child never writes its endpoint.
    monkeypatch.setattr(
        "cuvis_ai_core.orchestrator.spawner._ENDPOINT_POLL_TIMEOUT_SECONDS", 2.0
    )

    # Build a fake venv whose python is a stub script that exits non-zero.
    venv = tmp_path / "doomed_venv"
    if sys.platform == "win32":
        # On Windows we just symlink the real python and rely on the bad
        # bind address to make module import fail.
        return  # skip on Windows; behaviour exercised by the missing-venv test
    bin_dir = venv / "bin"
    bin_dir.mkdir(parents=True)
    target = bin_dir / "python"
    target.write_text("#!/bin/sh\nexit 7\n")
    target.chmod(0o755)

    spawner = LocalChildRuntimeSpawner()
    with pytest.raises(SpawnError):
        spawner.spawn(
            venv,
            cwd=declared_paths.output_dir,
            declared_paths=declared_paths,
        )


class _LiveProcess:
    """A process stand-in that stays alive while the endpoint is polled."""

    returncode = None

    def poll(self):
        return None


def test_endpoint_poll_retries_a_read_refused_while_the_child_renames_the_file(
    tmp_path: Path, monkeypatch
):
    """On Windows, opening the endpoint file in the instant the child moves it into place
    fails with a sharing violation (PermissionError); that is "not yet", not a failed spawn."""
    endpoint_file = tmp_path / "endpoint.txt"
    endpoint_file.write_text("127.0.0.1:50999", encoding="utf-8")
    real_read_text = Path.read_text
    refusals = []

    def read_text_refused_once(self, *args, **kwargs):
        if self == endpoint_file and not refusals:
            refusals.append(self)
            raise PermissionError(13, "Permission denied", str(self))
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text_refused_once)
    monkeypatch.setattr(
        "cuvis_ai_core.orchestrator.spawner._ENDPOINT_POLL_INTERVAL_SECONDS", 0.0
    )

    endpoint = LocalChildRuntimeSpawner()._wait_for_endpoint(
        endpoint_file, _LiveProcess()
    )

    assert endpoint == "127.0.0.1:50999"
    assert refusals == [endpoint_file]


def test_endpoint_poll_names_a_read_that_stays_refused_when_it_times_out(
    tmp_path: Path, monkeypatch
):
    """A refusal that never clears is a permissions problem, not a slow runtime: the
    timeout says so instead of reporting only that nothing was written."""
    endpoint_file = tmp_path / "endpoint.txt"
    endpoint_file.write_text("127.0.0.1:50999", encoding="utf-8")
    real_read_text = Path.read_text

    def read_text_always_refused(self, *args, **kwargs):
        if self == endpoint_file:
            raise PermissionError(13, "Permission denied", str(self))
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text_always_refused)
    monkeypatch.setattr(
        "cuvis_ai_core.orchestrator.spawner._ENDPOINT_POLL_TIMEOUT_SECONDS", 0.2
    )
    monkeypatch.setattr(
        "cuvis_ai_core.orchestrator.spawner._ENDPOINT_POLL_INTERVAL_SECONDS", 0.01
    )
    monkeypatch.delenv("CUVIS_RUNTIME_ENDPOINT_TIMEOUT_SECONDS", raising=False)

    class _Terminable(_LiveProcess):
        def terminate(self):
            pass

    with pytest.raises(SpawnError, match="refused.*Permission denied"):
        LocalChildRuntimeSpawner()._wait_for_endpoint(endpoint_file, _Terminable())


# ---------------------------------------------------------------------------
# _timeout_from_env
# ---------------------------------------------------------------------------


def test_timeout_from_env_unset_returns_default(monkeypatch):
    monkeypatch.delenv("CUVIS_TEST_TIMEOUT", raising=False)
    assert _timeout_from_env("CUVIS_TEST_TIMEOUT", 12.0) == 12.0


def test_timeout_from_env_valid_value_is_used(monkeypatch):
    monkeypatch.setenv("CUVIS_TEST_TIMEOUT", "3.5")
    assert _timeout_from_env("CUVIS_TEST_TIMEOUT", 12.0) == 3.5


def test_timeout_from_env_non_numeric_falls_back(monkeypatch):
    monkeypatch.setenv("CUVIS_TEST_TIMEOUT", "not-a-number")
    assert _timeout_from_env("CUVIS_TEST_TIMEOUT", 12.0) == 12.0


def test_timeout_from_env_non_positive_falls_back(monkeypatch):
    monkeypatch.setenv("CUVIS_TEST_TIMEOUT", "0")
    assert _timeout_from_env("CUVIS_TEST_TIMEOUT", 12.0) == 12.0
    monkeypatch.setenv("CUVIS_TEST_TIMEOUT", "-4")
    assert _timeout_from_env("CUVIS_TEST_TIMEOUT", 12.0) == 12.0


# ---------------------------------------------------------------------------
# format_exit_code
# ---------------------------------------------------------------------------


def test_format_exit_code_plain():
    assert format_exit_code(7) == "7"
    assert format_exit_code(0) == "0"


def test_format_exit_code_renders_windows_status_as_hex():
    assert format_exit_code(3221226505) == "3221226505 (0xC0000409)"


def test_format_exit_code_names_posix_signal():
    # SIGTERM exists in the signal module on every supported platform.
    assert format_exit_code(-15) == "-15 (SIGTERM)"


def test_format_exit_code_unknown_negative_stays_numeric():
    # No platform defines signal number 200.
    assert format_exit_code(-200) == "-200"


# ---------------------------------------------------------------------------
# _read_stderr_log
# ---------------------------------------------------------------------------


def test_read_stderr_log_none_or_missing_returns_empty(tmp_path: Path):
    assert _read_stderr_log(None) == ""
    assert _read_stderr_log(tmp_path / "absent.log") == ""


def test_read_stderr_log_reads_existing_file(tmp_path: Path):
    log = tmp_path / "stderr.log"
    log.write_text("traceback here", encoding="utf-8")
    assert _read_stderr_log(log) == "traceback here"


def test_read_stderr_log_reads_only_the_scan_window(tmp_path: Path):
    """A log larger than the scan window yields only its tail, never the head."""
    log = tmp_path / "stderr.log"
    window = _CRASH_STDERR_SCAN_BYTES
    log.write_text(
        "HEAD-MARKER " + "x" * (window * 2) + " TAIL-MARKER", encoding="utf-8"
    )
    out = _read_stderr_log(log)
    assert out.endswith("TAIL-MARKER")
    assert "HEAD-MARKER" not in out
    assert len(out.encode("utf-8")) <= window
    # The scan window is deliberately wider than the tail the client sees, so
    # extract_crash_summary can still find a cause that scrolled out of it.
    assert window > _CRASH_STDERR_TAIL_CHARS


def test_read_stderr_log_surfaces_oserror(tmp_path: Path, monkeypatch):
    log = tmp_path / "stderr.log"
    log.write_text("x", encoding="utf-8")

    def _boom(*args, **kwargs):
        raise OSError("disk gone")

    monkeypatch.setattr(Path, "open", _boom)
    out = _read_stderr_log(log)
    assert out.startswith("<unreadable stderr log")
    assert "disk gone" in out


# ---------------------------------------------------------------------------
# ChildHandle.terminate / kill, driven by a mocked Popen so the SIGTERM /
# kill escalation is deterministic and platform-independent.
# ---------------------------------------------------------------------------


def _fake_proc(*, poll, returncode=0):
    """Build a Popen stand-in. ``poll`` is a value or a side_effect list."""
    from unittest.mock import MagicMock

    proc = MagicMock(spec=subprocess.Popen)
    if isinstance(poll, list):
        proc.poll.side_effect = poll
    else:
        proc.poll.return_value = poll
    proc.returncode = returncode
    return proc


def _quiet_stub(monkeypatch, handle):
    """Replace handle.stub() with one whose StopRun is a no-op."""
    from unittest.mock import MagicMock

    stub = MagicMock()
    monkeypatch.setattr(handle, "stub", lambda: stub)
    return stub


def test_terminate_returns_returncode_when_already_dead():
    proc = _fake_proc(poll=4, returncode=4)
    handle = ChildHandle(endpoint="127.0.0.1:1", process=proc)
    assert handle.terminate() == 4
    proc.terminate.assert_not_called()
    proc.kill.assert_not_called()


def test_terminate_logs_already_dead_child():
    from loguru import logger as loguru_logger

    records: list[str] = []
    sink_id = loguru_logger.add(lambda m: records.append(str(m)), level="WARNING")
    try:
        proc = _fake_proc(poll=4, returncode=4)
        handle = ChildHandle(endpoint="127.0.0.1:1", process=proc)
        assert handle.terminate() == 4
    finally:
        loguru_logger.remove(sink_id)
    assert any("already dead" in record for record in records)


# ---------------------------------------------------------------------------
# dead_child_details: the post-mortem check the bridge runs after a
# forwarded RPC fails at the transport level.
# ---------------------------------------------------------------------------


def test_dead_child_details_returns_none_while_alive():
    proc = _fake_proc(poll=None, returncode=None)
    handle = ChildHandle(endpoint="127.0.0.1:1", process=proc)
    assert dead_child_details(handle, wait_s=0.01) is None
    proc.wait.assert_called_once()


def test_dead_child_details_reports_exit_code_and_stderr_tail(tmp_path):
    log = tmp_path / "child.stderr.log"
    log.write_text("...\nRuntimeError: CUDA out of memory\n", encoding="utf-8")
    proc = _fake_proc(poll=7, returncode=7)
    handle = ChildHandle(endpoint="127.0.0.1:1", process=proc, stderr_log=log)

    details = dead_child_details(handle)

    assert details is not None
    assert "exit code 7" in details
    assert "CUDA out of memory" in details
    proc.wait.assert_not_called()


def test_dead_child_details_waits_for_late_reap():
    # Field-observed race: the endpoint already refuses connections while
    # poll() still reports None; the short wait harvests the exit code.
    proc = _fake_proc(poll=[None, 3], returncode=3)
    handle = ChildHandle(endpoint="127.0.0.1:1", process=proc)

    details = dead_child_details(handle, wait_s=0.01)

    assert details is not None
    assert "exit code 3" in details
    proc.wait.assert_called_once()


def test_dead_child_details_missing_stderr_log():
    proc = _fake_proc(poll=9, returncode=9)
    handle = ChildHandle(endpoint="127.0.0.1:1", process=proc, stderr_log=None)
    details = dead_child_details(handle)
    assert details is not None
    assert "no stderr was captured" in details


def test_dead_child_details_tolerates_handle_without_process():
    from types import SimpleNamespace

    # Mirrors _InMemoryChildHandle: no process, no stderr_log attributes.
    assert dead_child_details(SimpleNamespace(returncode=None)) is None
    assert dead_child_details(SimpleNamespace()) is None


def test_dead_child_details_poll_only_never_waits():
    """``wait_s=0`` is the poll-only probe: a live child costs no latency."""
    proc = _fake_proc(poll=None, returncode=None)
    handle = ChildHandle(endpoint="127.0.0.1:1", process=proc)

    assert dead_child_details(handle, wait_s=0.0) is None

    proc.wait.assert_not_called()


def test_dead_child_details_reap_grace_comes_from_the_env(monkeypatch):
    """The default reap grace is the constant, overridable per deployment."""
    proc = _fake_proc(poll=[None, 4], returncode=4)
    handle = ChildHandle(endpoint="127.0.0.1:1", process=proc)
    monkeypatch.setenv(_DEAD_CHILD_REAP_ENV, "0.01")

    details = dead_child_details(handle)

    assert details is not None
    assert "exit code 4" in details
    proc.wait.assert_called_once_with(timeout=0.01)
    assert _DEAD_CHILD_REAP_SECONDS == 3.0


# ---------------------------------------------------------------------------
# extract_crash_summary: the cause must survive the shutdown noise that
# follows it in the log.
# ---------------------------------------------------------------------------


def test_extract_crash_summary_returns_the_tail_when_the_log_is_short():
    text = "line one\nRuntimeError: CUDA out of memory\n"
    assert extract_crash_summary(text) == text.strip()


def test_extract_crash_summary_keeps_an_oom_line_buried_under_noise():
    noise = "\n".join(f"shutting down worker {i}" for i in range(400))
    text = f"prelude\nRuntimeError: CUDA out of memory\n{noise}\n"
    assert len(noise) > 6000  # the crash line is far outside the tail

    summary = extract_crash_summary(text)

    assert summary.startswith("RuntimeError: CUDA out of memory")
    assert "shutting down worker 399" in summary
    assert len(summary) <= _CRASH_STDERR_TAIL_CHARS + 200


def test_extract_crash_summary_does_not_duplicate_a_line_already_in_the_tail():
    text = "noise\n" * 10 + "Fatal Python error: Aborted\n"
    summary = extract_crash_summary(text)
    assert summary.count("Fatal Python error") == 1


def test_extract_crash_summary_of_noise_only_is_just_the_tail():
    text = "x" * (_CRASH_STDERR_TAIL_CHARS * 2)
    summary = extract_crash_summary(text)
    assert summary == "x" * _CRASH_STDERR_TAIL_CHARS


def test_dead_child_details_surfaces_a_buried_oom_line(tmp_path):
    log = tmp_path / "child.stderr.log"
    noise = "\n".join(f"atexit chatter {i}" for i in range(500))
    log.write_text(
        f"start\ntorch.OutOfMemoryError: CUDA out of memory\n{noise}\n",
        encoding="utf-8",
    )
    proc = _fake_proc(poll=1, returncode=1)
    handle = ChildHandle(endpoint="127.0.0.1:1", process=proc, stderr_log=log)

    details = dead_child_details(handle)

    assert details is not None
    assert "OutOfMemoryError" in details


def test_terminate_graceful_stop_then_clean_exit(monkeypatch):
    proc = _fake_proc(poll=None)
    proc.wait.return_value = 0
    handle = ChildHandle(endpoint="127.0.0.1:1", process=proc)
    stub = _quiet_stub(monkeypatch, handle)
    assert handle.terminate(grace_s=2.0) == 0
    stub.StopRun.assert_called_once()
    proc.terminate.assert_not_called()


def test_terminate_tolerates_stoprun_rpc_error(monkeypatch):
    proc = _fake_proc(poll=None)
    proc.wait.return_value = 0
    handle = ChildHandle(endpoint="127.0.0.1:1", process=proc)
    stub = _quiet_stub(monkeypatch, handle)
    stub.StopRun.side_effect = grpc.RpcError("boom")
    assert handle.terminate(grace_s=2.0) == 0


def test_terminate_escalates_to_sigterm_then_succeeds(monkeypatch):
    proc = _fake_proc(poll=None)
    proc.wait.side_effect = [
        subprocess.TimeoutExpired(cmd="child", timeout=2.0),
        0,
    ]
    handle = ChildHandle(endpoint="127.0.0.1:1", process=proc)
    _quiet_stub(monkeypatch, handle)
    assert handle.terminate(grace_s=2.0) == 0
    proc.terminate.assert_called_once()


def test_terminate_escalates_to_kill_when_sigterm_ignored(monkeypatch):
    # poll: alive in terminate(), alive again inside kill().
    proc = _fake_proc(poll=[None, None], returncode=-9)
    proc.wait.side_effect = [
        subprocess.TimeoutExpired(cmd="child", timeout=2.0),
        subprocess.TimeoutExpired(cmd="child", timeout=2.0),
        subprocess.TimeoutExpired(cmd="child", timeout=5.0),
    ]
    handle = ChildHandle(endpoint="127.0.0.1:1", process=proc)
    _quiet_stub(monkeypatch, handle)
    assert handle.terminate(grace_s=2.0) == -9
    proc.terminate.assert_called_once()
    proc.kill.assert_called_once()


def test_kill_noop_when_already_dead():
    proc = _fake_proc(poll=0, returncode=0)
    handle = ChildHandle(endpoint="127.0.0.1:1", process=proc)
    assert handle.kill() == 0
    proc.kill.assert_not_called()


def test_close_channel_closes_open_channel():
    from unittest.mock import MagicMock

    proc = _fake_proc(poll=0, returncode=0)
    handle = ChildHandle(endpoint="127.0.0.1:1", process=proc)
    channel = MagicMock()
    handle._channel = channel
    handle.kill()  # routes through _close_channel
    channel.close.assert_called_once()
    assert handle._channel is None


# ---------------------------------------------------------------------------
# _wait_for_endpoint / _wait_for_health: death and timeout branches, driven
# by a mocked Popen so they are deterministic on every platform.
# ---------------------------------------------------------------------------


def test_wait_for_endpoint_surfaces_child_death(tmp_path: Path):
    spawner = LocalChildRuntimeSpawner()
    stderr = tmp_path / "stderr.log"
    stderr.write_text("ImportError: boom", encoding="utf-8")
    proc = _fake_proc(poll=7, returncode=7)
    with pytest.raises(SpawnError, match="exited before reporting"):
        spawner._wait_for_endpoint(tmp_path / "endpoint.txt", proc, stderr_log=stderr)


def test_wait_for_endpoint_times_out(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        "cuvis_ai_core.orchestrator.spawner._ENDPOINT_POLL_TIMEOUT_SECONDS", 0.2
    )
    spawner = LocalChildRuntimeSpawner()
    proc = _fake_proc(poll=None)
    with pytest.raises(SpawnError, match="did not write endpoint"):
        spawner._wait_for_endpoint(tmp_path / "endpoint.txt", proc)
    proc.terminate.assert_called_once()


def test_wait_for_health_surfaces_child_death(tmp_path: Path):
    spawner = LocalChildRuntimeSpawner()
    stderr = tmp_path / "stderr.log"
    stderr.write_text("segfault", encoding="utf-8")
    proc = _fake_proc(poll=1, returncode=1)
    handle = ChildHandle(endpoint="127.0.0.1:1", process=proc, stderr_log=stderr)
    with pytest.raises(SpawnError, match="died before HealthCheck"):
        spawner._wait_for_health(handle)


def test_wait_for_health_times_out_when_never_serving(monkeypatch):
    from unittest.mock import MagicMock

    monkeypatch.setattr(
        "cuvis_ai_core.orchestrator.spawner._HEALTH_POLL_TIMEOUT_SECONDS", 0.2
    )
    monkeypatch.setattr(
        "cuvis_ai_core.orchestrator.spawner._HEALTH_POLL_INTERVAL_SECONDS", 0.05
    )
    spawner = LocalChildRuntimeSpawner()
    proc = _fake_proc(poll=None)
    handle = ChildHandle(endpoint="127.0.0.1:1", process=proc)
    stub = MagicMock()
    stub.HealthCheck.side_effect = grpc.RpcError("not up yet")
    monkeypatch.setattr(handle, "stub", lambda: stub)
    with pytest.raises(SpawnError, match="did not become SERVING"):
        spawner._wait_for_health(handle)


# ---------------------------------------------------------------------------
# Endpoint deadline: 600 s by default, the seconds until the file appeared logged
# ---------------------------------------------------------------------------


def test_endpoint_deadline_default_is_600_seconds():
    from cuvis_ai_core.orchestrator import spawner as spawner_mod

    assert spawner_mod._ENDPOINT_POLL_TIMEOUT_SECONDS == 600.0


def test_wait_for_endpoint_logs_the_seconds_until_the_file_appeared(tmp_path: Path):
    from loguru import logger

    spawner = LocalChildRuntimeSpawner()
    endpoint = tmp_path / "endpoint.txt"
    endpoint.write_text("127.0.0.1:5555", encoding="utf-8")
    proc = _fake_proc(poll=None)
    messages: list[str] = []
    handler = logger.add(
        lambda msg: messages.append(msg.record["message"]), level="INFO"
    )
    try:
        assert spawner._wait_for_endpoint(endpoint, proc) == "127.0.0.1:5555"
    finally:
        logger.remove(handler)
    assert any("endpoint after" in m for m in messages)
