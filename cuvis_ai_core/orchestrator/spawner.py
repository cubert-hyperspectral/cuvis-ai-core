"""Child runtime spawner — the single seam a future sandbox layer replaces.

The local implementation launches a ``python -m cuvis_ai_core.run_runtime``
subprocess inside the composed venv. The child binds an ephemeral
loopback TCP port and writes its endpoint to a file the parent reads;
that decouples the two so we don't race on port allocation. Once the
endpoint file appears, the parent ``HealthCheck``-polls the gRPC stub
until SERVING, then returns the handle.

The spawner is the single place that decides what env vars the child
inherits:

- ``PATH`` is prepended with the child venv's ``bin`` / ``Scripts`` so
  bundled scripts resolve first.
- ``PYTHONPATH`` is **left unset** — launching ``venv_python`` already
  gives the child the right ``sys.path`` via the venv's site-packages
  and any editable ``.pth`` files uv installed. Overriding
  ``PYTHONPATH`` risks hiding legitimately installed packages.
- ``HOME`` is pointed at a run-scoped scratch dir so libraries that
  assume ``HOME`` exists (``huggingface_hub``, ``matplotlib``,
  ``transformers``, Jupyter, pip cache) write there instead of the
  real user ``HOME``.
- HF / torch weight caches are pointed at one shared, persistent model
  cache (``model_cache_env``) and the child runs ``HF_HUB_OFFLINE=1`` so
  it resolves weights from that pre-provisioned cache instead of
  re-downloading into the wiped per-run ``HOME``.
- CUDA-related vars pass through when GPU is requested.
- SSH agent socket, ``AWS_*``, ``GITHUB_*``, ``.env`` bleed-through, and
  other implicit credentials are excluded, ``HF_TOKEN`` /
  ``HUGGINGFACE_HUB_TOKEN`` included: the child runs untrusted plugin code,
  so it never receives the token. Gated weights are provisioned into the
  shared cache out-of-band by a trusted tool (the ``download-model`` CLI or
  the CUVIS.NEXT provisioning action); see ``model_cache`` and the
  sandbox-seams tests.
- The server's own token (``CUVIS_GRPC_TOKEN``) is excluded too. The child
  gets a fresh token of its own instead (``CUVIS_RUNTIME_TOKEN``), checks it
  on every call, and the handle sends it; another local process that finds
  the child's port is refused.
"""

from __future__ import annotations

import contextlib
import os
import re
import secrets
import shutil
import signal
import subprocess
import tempfile
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import grpc
from cuvis_ai_schemas.grpc.v1 import cuvis_ai_pb2, cuvis_ai_pb2_grpc
from loguru import logger

from cuvis_ai_core.orchestrator.env_config import number_from_env
from cuvis_ai_core.orchestrator.model_cache import model_cache_env
from cuvis_ai_core.orchestrator.venv_paths import venv_bin_dir, venv_python
from cuvis_ai_core.utils.grpc_auth import (
    RUNTIME_TOKEN_ENV,
    TOKEN_ENV,
    authorized_channel,
)

# Child-runtime startup deadlines (seconds), both overridable via env (unset,
# non-positive or invalid falls back to the default). The endpoint deadline
# covers the child's imports: the first CUDA-torch import in a freshly composed
# venv on Windows took 118 s on a laptop whose disk was also serving a cache
# eviction, so the default is 600 s. A child that exits is reported the moment
# it does, whatever the deadline. The health deadline starts once the child
# listens and stays at 120 s.
_ENDPOINT_POLL_TIMEOUT_SECONDS = 600.0
_ENDPOINT_POLL_TIMEOUT_ENV = "CUVIS_RUNTIME_ENDPOINT_TIMEOUT_SECONDS"
_ENDPOINT_POLL_INTERVAL_SECONDS = 0.05
_HEALTH_POLL_TIMEOUT_SECONDS = 120.0
_HEALTH_POLL_TIMEOUT_ENV = "CUVIS_RUNTIME_HEALTH_TIMEOUT_SECONDS"
_HEALTH_POLL_INTERVAL_SECONDS = 0.2
_HEALTHCHECK_RPC_TIMEOUT_SECONDS = 1.0
_STOP_RUN_RPC_TIMEOUT_CAP_SECONDS = 5.0
_TERMINATE_KILL_WAIT_SECONDS = 5.0
_GRACEFUL_WAIT_FLOOR_SECONDS = 1.0
_CRASH_STDERR_TAIL_CHARS = 2048
# How much of the child's stderr is scanned for a crash marker. The tail that
# reaches the client stays _CRASH_STDERR_TAIL_CHARS, but a native abort or an
# OOM traceback is often followed by thousands of characters of shutdown noise,
# so the cause has to be looked for further back.
_CRASH_STDERR_SCAN_BYTES = 64 * 1024
# Grace given to a child that refused a connection but has not been reaped yet.
# Three seconds because a Windows fatal-exception exit (and the crash dump the
# OS may write first) has been seen to take well over one.
_DEAD_CHILD_REAP_SECONDS = 3.0
_DEAD_CHILD_REAP_ENV = "CUVIS_RUNTIME_DEAD_CHILD_REAP_SECONDS"

# Lines worth surfacing even when they scrolled out of the stderr tail: the
# ones that name the cause of a child death.
_CRASH_MARKER_PATTERN = re.compile(
    r"OutOfMemoryError|CUDA out of memory|CUDA error|Traceback"
    r"|Fatal Python error|\w+Error:"
)

# CUDA device-selection vars dropped from the child env when GPU is not
# requested. LD_LIBRARY_PATH is deliberately NOT in this set: it is the
# dynamic-linker search path the child interpreter (and torch's own shared
# libraries) may need to start at all. Dropping it made the child exit 127
# before Python could run on runners whose interpreter resolves its libs via
# LD_LIBRARY_PATH.
_CUDA_VARS = (
    "CUDA_VISIBLE_DEVICES",
    "CUDA_HOME",
    "CUDA_PATH",
    "NVIDIA_VISIBLE_DEVICES",
)


def _timeout_from_env(env_name: str, default: float) -> float:
    """Read a positive float timeout from ``env_name``; fall back to ``default``."""
    return number_from_env(env_name, default, cast=float, allow_zero=False)


# Env vars that must never leak from the parent into the child, stripped
# after the initial os.environ copy. Exact names are removed outright;
# any var whose name starts with one of the prefixes is removed too.
# This is a best-effort deny-list, deliberately non-exhaustive: the child
# runs plugin code, so the principled boundary is an allow-list of the
# vars the runtime actually needs. Until that exists, keep this list
# covering the common credential carriers.
_DENY_EXACT = frozenset(
    {
        "PYTHONPATH",  # uv's .pth files handle site-packages; PYTHONPATH would shadow
        TOKEN_ENV,  # the server's token; the child gets its own (RUNTIME_TOKEN_ENV)
        "SSH_AUTH_SOCK",
        "SSH_AGENT_PID",
        "GH_TOKEN",
        "GITLAB_TOKEN",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        # The HF token env vars are stripped: the child runs untrusted plugin
        # code, so it must not receive a live credential. Gated weights are
        # provisioned into the shared model cache out-of-band by a trusted tool
        # (see model_cache_env and test_sandbox_seams.py). huggingface_hub reads
        # HF_TOKEN or the legacy HUGGING_FACE_HUB_TOKEN (with the underscore);
        # the token FILE is denied separately by pinning HF_TOKEN_PATH in
        # _build_child_env. HUGGINGFACE_HUB_TOKEN (no underscore) is not read by
        # current huggingface_hub, but is kept as harmless belt-and-suspenders.
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "HUGGINGFACE_HUB_TOKEN",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "DATABASE_URL",
        "REDIS_URL",
        "MONGODB_URI",
        "SLACK_TOKEN",
        "SLACK_BOT_TOKEN",
        "NPM_TOKEN",
        "PYPI_TOKEN",
        "TWILIO_AUTH_TOKEN",
        "SENTRY_DSN",
        "DOCKERHUB_TOKEN",
        "DOCKER_PASSWORD",
    }
)
_DENY_PREFIXES = (
    "AWS_",
    "GITHUB_",
    "AZURE_",
    "STRIPE_",
    "GCP_",
    "CLOUDFLARE_",
    "DIGITALOCEAN_",
)


def format_exit_code(code: int) -> str:
    """Render a child exit code with its platform-specific reading.

    Windows fatal exceptions surface as large unsigned ints — append the
    NTSTATUS hex (``3221226505 (0xC0000409)``); POSIX signal deaths are
    negative — append the signal name (``-9 (SIGKILL)``).
    """
    if code < 0:
        with contextlib.suppress(ValueError):
            return f"{code} ({signal.Signals(-code).name})"
        return str(code)
    if code > 255:
        return f"{code} (0x{code & 0xFFFFFFFF:08X})"
    return str(code)


def _read_stderr_log(path: Path | None) -> str:
    """Read the tail of the child's captured stderr file for post-mortem display.

    Only the last ``_CRASH_STDERR_SCAN_BYTES`` are read, so retries
    against an already-dead child never re-read a huge log end to end.
    That window is wider than the tail that reaches the client because
    :func:`extract_crash_summary` looks through it for the line that
    names the cause. The seek can land mid-codepoint, hence the
    byte-level read decoded with ``errors="replace"``. Returns ``""`` if
    the file is missing — callers fall back to a generic crash message in
    that case.
    """
    if path is None or not path.exists():
        return ""
    try:
        with path.open("rb") as fh:
            size = fh.seek(0, os.SEEK_END)
            fh.seek(max(0, size - _CRASH_STDERR_SCAN_BYTES))
            return fh.read().decode("utf-8", errors="replace")
    except OSError as exc:
        return f"<unreadable stderr log {path}: {exc}>"


def extract_crash_summary(stderr_text: str) -> str:
    """Condense a child's stderr into the part worth putting in an error detail.

    The last ``_CRASH_STDERR_TAIL_CHARS`` characters are the base, because the death is
    usually the last thing in the log. When the process kept writing
    afterwards (atexit handlers, a dying dataloader's worker chatter) the
    cause scrolls out of that window, so the last line matching a known
    crash marker is prepended when it is not in the tail already.
    """
    tail = stderr_text[-_CRASH_STDERR_TAIL_CHARS:].strip()
    marker_line = ""
    for line in stderr_text.splitlines():
        if _CRASH_MARKER_PATTERN.search(line):
            marker_line = line.strip()
    if not marker_line or marker_line in tail:
        return tail
    if not tail:
        return marker_line
    return f"{marker_line}\n[...]\n{tail}"


def dead_child_details(handle, *, wait_s: float | None = None) -> str | None:
    """Post-mortem line for a child that has exited, or ``None`` while it lives.

    Called after a forwarded RPC failed at the transport level. At the
    instant of death the child's endpoint can already refuse connections
    while ``poll()`` still reports ``None``, so the process is given
    ``wait_s`` seconds to be reaped before its exit code is read;
    ``wait_s=0`` makes the probe poll-only, which is what callers pass
    when the failing status could equally have come from a live child.
    ``None`` (the default) resolves the reap grace from
    ``$CUVIS_RUNTIME_DEAD_CHILD_REAP_SECONDS`` or its default.

    ``None`` means the child is alive and the caller should propagate the
    RPC status verbatim. ``getattr`` defaults keep test doubles and the
    in-memory handle (no ``process`` / ``stderr_log``) on the ``None`` path.
    """
    if wait_s is None:
        wait_s = _timeout_from_env(_DEAD_CHILD_REAP_ENV, _DEAD_CHILD_REAP_SECONDS)
    process = getattr(handle, "process", None)
    if process is not None and process.poll() is None:
        if wait_s <= 0:
            return None
        with contextlib.suppress(Exception):
            process.wait(timeout=wait_s)
    code = getattr(handle, "returncode", None)
    if code is None:
        return None
    details = f"child runtime exited unexpectedly (exit code {format_exit_code(code)})"
    summary = extract_crash_summary(
        _read_stderr_log(getattr(handle, "stderr_log", None))
    )
    if summary:
        return f"{details}: {summary}"
    return f"{details} (no stderr was captured)"


def _is_denied(name: str) -> bool:
    """True if ``name`` is on the deny list, by exact name or by prefix."""
    return name in _DENY_EXACT or name.startswith(_DENY_PREFIXES)


class SpawnError(RuntimeError):
    """Raised when the child runtime cannot be launched or reached."""


@dataclass(frozen=True)
class DeclaredPaths:
    """Filesystem paths the child is permitted to read / write.

    Forwarded into ``InitializeSession`` so a future FS sandbox knows
    the bind-mount set without rummaging through per-request payloads.
    """

    output_dir: Path
    scratch_dir: Path


@dataclass
class ChildHandle:
    """Live reference to a running child runtime process.

    ``endpoint`` is the ``host:port`` the parent's :func:`stub` talks
    to. ``terminate`` / ``kill`` are the graceful and forced shutdown
    paths the orchestrator calls on session close or crash recovery.
    ``stderr_log`` points at the file that captures the child's
    stderr — read on crash to surface a useful error.
    """

    endpoint: str
    process: subprocess.Popen
    stderr_log: Path | None = None
    stdout_log: Path | None = None
    # The token the child checks on every call; None for a child started without one.
    token: str | None = field(default=None, repr=False)
    # Set by the parent right before it stops this child on purpose (a pipeline
    # switch replaced it, or the session closed). A request that still reaches
    # the handle afterwards is then answered as a replacement, not as a crash:
    # the exit code the parent caused is not a postmortem worth preserving.
    retired_by_parent: bool = field(default=False, init=False)
    _channel: grpc.Channel | None = field(default=None, init=False, repr=False)

    def stub(self) -> cuvis_ai_pb2_grpc.RunRuntimeStub:
        """The child's ``RunRuntimeStub`` on a lazily opened loopback channel."""
        if self._channel is None:
            # No message-size cap: the parent fully trusts its own child on
            # loopback, and inference responses (full RGB + score tensors) can
            # be hundreds of MB. The child server already sends with -1; without
            # matching it here the parent rejects the response at gRPC's 4 MB
            # default receive limit.
            self._channel = grpc.insecure_channel(
                self.endpoint,
                options=[
                    ("grpc.max_send_message_length", -1),
                    ("grpc.max_receive_message_length", -1),
                ],
            )
            if self.token:
                self._channel = authorized_channel(self._channel, self.token)
        return cuvis_ai_pb2_grpc.RunRuntimeStub(self._channel)

    def terminate(self, grace_s: float = 5.0) -> int | None:
        """Politely ask the child to exit; hard-kill after ``grace_s``.

        Returns the process exit code (``None`` if already dead).
        """
        if self.process.poll() is not None:
            logger.warning(
                f"Child runtime at {self.endpoint} was already dead when "
                f"terminate() was called "
                f"(exit code {format_exit_code(self.process.returncode)})."
            )
            self._close_channel()
            return self.process.returncode

        # Send a graceful StopRun if we can still talk to it.
        try:
            self.stub().StopRun(
                cuvis_ai_pb2.StopRunRequest(grace_seconds=int(grace_s)),
                timeout=min(grace_s, _STOP_RUN_RPC_TIMEOUT_CAP_SECONDS),
            )
        except grpc.RpcError as exc:
            logger.info(f"StopRun RPC failed (continuing with terminate): {exc}")

        try:
            return self.process.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            # Popen.terminate() is SIGTERM on POSIX but TerminateProcess on
            # Windows — say "terminating", not "SIGTERM", so Windows logs
            # don't suggest a graceful signal that never existed.
            logger.warning(
                f"Child runtime at {self.endpoint} did not exit within "
                f"{grace_s}s; terminating the process."
            )

        self.process.terminate()
        try:
            return self.process.wait(timeout=max(grace_s, _GRACEFUL_WAIT_FLOOR_SECONDS))
        except subprocess.TimeoutExpired:
            logger.warning(
                f"Child runtime at {self.endpoint} still alive after terminate; "
                f"killing."
            )
        return self.kill()

    def kill(self) -> int | None:
        """Send the platform's hard-kill signal and wait for the process to die."""
        if self.process.poll() is None:
            self.process.kill()
            try:
                self.process.wait(timeout=_TERMINATE_KILL_WAIT_SECONDS)
            except subprocess.TimeoutExpired:
                logger.error(f"Child at {self.endpoint} did not die after kill().")
        self._close_channel()
        return self.process.returncode

    @property
    def returncode(self) -> int | None:
        """Exit code of the child process, ``None`` while it is running."""
        return self.process.poll()

    def _close_channel(self) -> None:
        """Close the gRPC channel if one was opened; a failure is only logged."""
        if self._channel is not None:
            try:
                self._channel.close()
            except Exception as exc:  # pragma: no cover - best effort
                logger.debug(f"channel close error: {exc}")
            self._channel = None


class ChildRuntimeSpawner(ABC):
    """Abstract spawn surface.

    Concrete spawners (a local subprocess today; job-object or container
    variants later) implement ``spawn`` without touching callers.
    """

    @abstractmethod
    def spawn(
        self,
        venv_path: Path,
        *,
        cwd: Path,
        declared_paths: DeclaredPaths,
        request_gpu: bool = False,
    ) -> ChildHandle:
        """Launch a child runtime from ``venv_path`` and return its handle."""


class LocalChildRuntimeSpawner(ChildRuntimeSpawner):
    """Spawns the child runtime as a local subprocess.

    The default subprocess-based implementation. The interface is
    stable; future sandboxed variants implement the same ``spawn``
    signature.
    """

    def spawn(
        self,
        venv_path: Path,
        *,
        cwd: Path,
        declared_paths: DeclaredPaths,
        request_gpu: bool = False,
    ) -> ChildHandle:
        """Launch the child as a local subprocess and wait until it serves."""
        python = venv_python(venv_path)
        if not python.exists():
            raise SpawnError(
                f"Child venv has no python at {python}. Did compose_env complete?"
            )

        endpoint_dir = Path(tempfile.mkdtemp(prefix="cuvis_runtime_endpoint_"))
        endpoint_file = endpoint_dir / "endpoint.txt"
        token = secrets.token_urlsafe(32)
        env = self._build_child_env(
            venv_path=venv_path,
            declared_paths=declared_paths,
            request_gpu=request_gpu,
            runtime_token=token,
        )
        # Capture child stdout/stderr to files in the declared scratch
        # dir rather than ``subprocess.PIPE``. With PIPE the parent must
        # actively drain the OS pipe (~64 KB on Windows) or the child's
        # next write blocks forever — a deadlock loguru triggered
        # reliably while preinstalled plugins were being registered.
        # File sinks have no such limit, and we can still read them on
        # crash to surface the failure to the caller.
        log_dir = declared_paths.scratch_dir / "runtime"
        log_dir.mkdir(parents=True, exist_ok=True)
        stdout_path = log_dir / "child.stdout.log"
        stderr_path = log_dir / "child.stderr.log"
        cmd = [
            str(python),
            "-m",
            "cuvis_ai_core.run_runtime",
            "--endpoint-file",
            str(endpoint_file),
        ]
        logger.info(
            f"Spawning child runtime: {' '.join(cmd)} "
            f"(stdout→{stdout_path}, stderr→{stderr_path})"
        )
        # Open the log sinks inside an ExitStack so they are always
        # closed — even if Popen (or the second open) raises before the
        # main try/finally below is entered. The child inherits duplicate
        # descriptors, so closing the parent's copies leaves its writes
        # uninterrupted.
        with contextlib.ExitStack() as log_files:
            stdout_fh = log_files.enter_context(stdout_path.open("w", encoding="utf-8"))
            stderr_fh = log_files.enter_context(stderr_path.open("w", encoding="utf-8"))
            process = subprocess.Popen(
                cmd,
                cwd=str(cwd),
                env=env,
                stdout=stdout_fh,
                stderr=stderr_fh,
                text=True,
            )

            try:
                endpoint = self._wait_for_endpoint(
                    endpoint_file, process, stderr_log=stderr_path
                )
                handle = ChildHandle(
                    endpoint=endpoint,
                    process=process,
                    stderr_log=stderr_path,
                    stdout_log=stdout_path,
                    token=token,
                )
                self._wait_for_health(handle)
            except SpawnError:
                if process.poll() is None:
                    process.terminate()
                raise
            finally:
                shutil.rmtree(endpoint_dir, ignore_errors=True)
        return handle

    def _build_child_env(
        self,
        *,
        venv_path: Path,
        declared_paths: DeclaredPaths,
        request_gpu: bool,
        runtime_token: str | None = None,
    ) -> dict[str, str]:
        """Build the curated env handed to the child process.

        Starts from the parent's full environment so platform-mandatory
        vars (``SystemRoot`` / ``APPDATA`` on Windows, the system ``PATH``,
        ``PATHEXT``, etc.) are inherited and the venv's ``pyvenv.cfg``
        loads correctly. Then strips a deny-list of credential / API-key
        env vars, overrides ``HOME`` / ``TEMP`` to run-scoped scratch
        dirs, and prepends the venv's bin/Scripts directory to ``PATH``.
        ``PYTHONPATH`` is always cleared — uv's ``.pth`` files handle
        site-packages, and inheriting ``PYTHONPATH`` would risk
        shadowing the composed venv's packages.
        """
        env = {k: v for k, v in os.environ.items() if not _is_denied(k)}
        env.pop(RUNTIME_TOKEN_ENV, None)
        if runtime_token:
            env[RUNTIME_TOKEN_ENV] = runtime_token

        # When GPU is not requested, drop CUDA_* so the child does not
        # inherit an explicit device selection. NOTE: popping these vars
        # does not actually hide GPUs — torch still sees all visible devices
        # by default. Truly hiding the GPU needs CUDA_VISIBLE_DEVICES set to
        # "" (empty); that device/egress policy is left to a future sandbox
        # layer.
        if not request_gpu:
            for var in _CUDA_VARS:
                env.pop(var, None)

        # Fake HOME / scratch redirects (libraries assume HOME exists).
        fake_home = declared_paths.output_dir / ".home"
        env["HOME"] = str(fake_home)
        env["USERPROFILE"] = str(fake_home)
        env["TEMP"] = str(declared_paths.scratch_dir)
        env["TMP"] = str(declared_paths.scratch_dir)
        env["TMPDIR"] = str(declared_paths.scratch_dir)

        # Point HF / torch weight caches at one shared, persistent model cache and
        # run the child HF_HUB_OFFLINE=1 so it resolves weights from that
        # pre-provisioned cache instead of re-downloading into the wiped per-run
        # HOME. The HF token is denied above; weights are provisioned
        # out-of-band by a trusted tool, never fetched by the untrusted child.
        env.update(model_cache_env(env))

        # Close the HF token-FILE vector. huggingface_hub.get_token() falls back
        # from the (denied) env-var token to a token file whose location derives
        # from HF_TOKEN_PATH -> HF_HOME/token -> XDG_CACHE_HOME/.../token. Rather
        # than enumerate every locator var, pin HF_TOKEN_PATH (which outranks them
        # all) at a guaranteed-absent file under the per-run scratch dir: the
        # child then resolves NO token regardless of the operator's HF_HOME /
        # XDG_CACHE_HOME. _get_token_from_file() catches FileNotFoundError and
        # returns None, so this cannot raise. HF_HOME is dropped too: model_cache_env
        # has already read it to resolve HF_HUB_CACHE (which outranks HF_HOME/hub),
        # so the child keeps the resolved weight cache but not a pointer into the
        # operator's real HF home.
        env.pop("HF_HOME", None)
        env["HF_TOKEN_PATH"] = str(declared_paths.scratch_dir / ".no-hf-token")

        # PATH: prepend the venv's bin/Scripts so child scripts resolve.
        bin_dir = venv_bin_dir(venv_path)
        env["PATH"] = _prepend_path(env.get("PATH", ""), str(bin_dir))
        return env

    def _wait_for_endpoint(
        self,
        endpoint_file: Path,
        process: subprocess.Popen,
        *,
        stderr_log: Path | None = None,
    ) -> str:
        """Poll for the child's endpoint file; ``SpawnError`` on exit or timeout."""
        timeout_s = _timeout_from_env(
            _ENDPOINT_POLL_TIMEOUT_ENV, _ENDPOINT_POLL_TIMEOUT_SECONDS
        )
        started = time.monotonic()
        deadline = started + timeout_s
        refused: PermissionError | None = None
        while time.monotonic() < deadline:
            if process.poll() is not None:
                stderr = _read_stderr_log(stderr_log)
                raise SpawnError(
                    f"Child runtime exited before reporting an endpoint "
                    f"(returncode={process.returncode}). stderr:\n{stderr}"
                )
            if endpoint_file.exists():
                try:
                    text = endpoint_file.read_text(encoding="utf-8").strip()
                    refused = None
                except PermissionError as exc:
                    # Windows refuses the open in the instant the child moves the file
                    # into place (a sharing violation); the next poll reads it.
                    if refused is None:
                        logger.debug(f"Endpoint file read refused, retrying: {exc}")
                    refused = exc
                    text = ""
                if text:
                    logger.info(
                        "Child runtime reported its endpoint after "
                        f"{time.monotonic() - started:.1f}s"
                    )
                    return text
            time.sleep(_ENDPOINT_POLL_INTERVAL_SECONDS)
        process.terminate()
        if refused is not None:
            raise SpawnError(
                f"Child runtime wrote its endpoint file, but reading it was refused "
                f"until the {timeout_s}s deadline: {refused}"
            )
        raise SpawnError(f"Child runtime did not write endpoint within {timeout_s}s.")

    def _wait_for_health(self, handle: ChildHandle) -> None:
        """Poll the child's health RPC until it answers; ``SpawnError`` otherwise."""
        timeout_s = _timeout_from_env(
            _HEALTH_POLL_TIMEOUT_ENV, _HEALTH_POLL_TIMEOUT_SECONDS
        )
        deadline = time.monotonic() + timeout_s
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            if handle.process.poll() is not None:
                stderr = _read_stderr_log(handle.stderr_log)
                raise SpawnError(
                    f"Child runtime died before HealthCheck succeeded "
                    f"(returncode={handle.process.returncode}). stderr:\n{stderr}"
                )
            try:
                response = handle.stub().HealthCheck(
                    cuvis_ai_pb2.HealthCheckRequest(),
                    timeout=_HEALTHCHECK_RPC_TIMEOUT_SECONDS,
                )
                if (
                    response.status
                    == cuvis_ai_pb2.HealthCheckResponse.SERVING_STATUS_SERVING
                ):
                    return
            except grpc.RpcError as exc:
                last_error = exc
            time.sleep(_HEALTH_POLL_INTERVAL_SECONDS)
        raise SpawnError(
            f"Child runtime at {handle.endpoint} did not become SERVING within "
            f"{timeout_s}s. Last error: {last_error}"
        )


def _prepend_path(existing: str, new_entry: str) -> str:
    """``new_entry`` in front of the ``os.pathsep``-separated ``existing`` list."""
    if not existing:
        return new_entry
    return f"{new_entry}{os.pathsep}{existing}"
