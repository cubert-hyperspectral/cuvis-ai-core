"""Composer end to end with the real uv: console scripts survive the publish rename.

Every other composer test mocks uv. These build a real cache entry offline,
from a hand-made wheel that declares one console script, and run that script
from the published entry. uv writes the absolute python path of the folder a
venv is created in into every launcher, so a venv the composer builds in
``<digest>.building.<pid>.<rand>`` and then renames to ``<digest>`` only keeps
working launchers when it was created relocatable.

No network: ``UV_OFFLINE`` with a private cache, and the base interpreter of
the running Python first on PATH so uv finds it without a download.
"""

from __future__ import annotations

import base64
import hashlib
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest
import tomli_w

from cuvis_ai_core.orchestrator import composer as composer_mod
from cuvis_ai_core.orchestrator import uv_runner
from cuvis_ai_core.orchestrator.cache_key import CoreSource
from cuvis_ai_core.orchestrator.composer import compose_env
from cuvis_ai_core.orchestrator.venv_paths import venv_bin_dir


def _uv_resolves() -> bool:
    try:
        uv_runner._uv_executable()
    except uv_runner.UvRunnerError:
        return False
    return True


pytestmark = pytest.mark.skipif(not _uv_resolves(), reason="needs the uv binary")

_MARKER = "tiny console script ran"
_CORE = CoreSource(kind="pypi", identity="cuvis-ai-core==0.0.0")


def _record_line(name: str, data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
    return f"{name},sha256={digest.decode()},{len(data)}"


def _tiny_wheel(directory: Path) -> Path:
    """A pure-Python wheel whose only content is the ``tiny`` console script."""
    files = {
        "tiny/__init__.py": f"def main():\n    print({_MARKER!r})\n".encode(),
        "tiny-0.1.0.dist-info/METADATA": (
            b"Metadata-Version: 2.1\nName: tiny\nVersion: 0.1.0\n"
        ),
        "tiny-0.1.0.dist-info/WHEEL": (
            b"Wheel-Version: 1.0\nGenerator: cuvis-ai-core-tests\n"
            b"Root-Is-Purelib: true\nTag: py3-none-any\n"
        ),
        "tiny-0.1.0.dist-info/entry_points.txt": b"[console_scripts]\ntiny = tiny:main\n",
    }
    record_name = "tiny-0.1.0.dist-info/RECORD"
    record = [_record_line(name, data) for name, data in files.items()]
    record.append(f"{record_name},,")
    wheel = directory / "tiny-0.1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
        archive.writestr(record_name, "\n".join(record) + "\n")
    return wheel


def _runtime_project(wheel: Path) -> str:
    """Stands in for the runtime pyproject: the same Python pin, one local wheel."""
    return tomli_w.dumps(
        {
            "project": {
                "name": "relocatable-probe",
                "version": "0",
                "requires-python": composer_mod._PARENT_PYTHON_REQUIRES,
                "dependencies": ["tiny"],
            },
            "tool": {"uv": {"sources": {"tiny": {"path": wheel.as_posix()}}}},
        }
    )


@pytest.fixture()
def offline_uv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Environment of the uv subprocesses: offline, private cache, base python on PATH.

    The composer's uv functions are set back to the real ones, so a test
    elsewhere that leaves a mock behind cannot turn this into a mocked run.
    """
    for name in ("uv_lock", "uv_venv", "uv_sync"):
        monkeypatch.setattr(composer_mod, name, getattr(uv_runner, name))
    monkeypatch.setenv("UV_OFFLINE", "1")
    monkeypatch.setenv("UV_PYTHON_DOWNLOADS", "never")
    monkeypatch.setenv("UV_LINK_MODE", "copy")
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "uv-cache"))
    monkeypatch.delenv("UV_PYTHON", raising=False)
    monkeypatch.delenv("UV_PROJECT_ENVIRONMENT", raising=False)
    base = Path(sys.base_prefix)
    base_bin = base if sys.platform == "win32" else base / "bin"
    monkeypatch.setenv("PATH", f"{base_bin}{os.pathsep}{os.environ.get('PATH', '')}")


def _compose_tiny(tmp_path: Path) -> Path:
    wheel = _tiny_wheel(tmp_path)
    with patch.object(
        composer_mod, "build_runtime_pyproject", return_value=_runtime_project(wheel)
    ):
        return compose_env(
            {}, core_source=_CORE, cache_root=tmp_path / "run-cache", evict=False
        )


def _run_tiny(venv: Path) -> subprocess.CompletedProcess[str]:
    script = venv_bin_dir(venv) / ("tiny.exe" if sys.platform == "win32" else "tiny")
    assert script.is_file(), f"{script} was not installed"
    return subprocess.run(
        [str(script)], capture_output=True, text=True, timeout=120, check=False
    )


@pytest.mark.usefixtures("offline_uv")
def test_console_script_of_a_published_entry_runs(tmp_path: Path):
    venv = _compose_tiny(tmp_path)

    assert ".building." not in str(venv)
    cfg = (venv / "pyvenv.cfg").read_text(encoding="utf-8")
    assert "relocatable = true" in cfg
    result = _run_tiny(venv)
    assert result.returncode == 0, result.stderr
    assert _MARKER in result.stdout


@pytest.mark.usefixtures("offline_uv")
def test_exported_project_environment_does_not_redirect_the_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A server started from a shell that exports ``UV_PROJECT_ENVIRONMENT``.

    ``uv sync`` honours the variable; without the composer's pin it fills that
    folder while the entry publishes an empty ``.venv``.
    """
    elsewhere = tmp_path / "elsewhere"
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(elsewhere))

    venv = _compose_tiny(tmp_path)

    result = _run_tiny(venv)
    assert result.returncode == 0, result.stderr
    assert _MARKER in result.stdout
    assert not elsewhere.exists()
