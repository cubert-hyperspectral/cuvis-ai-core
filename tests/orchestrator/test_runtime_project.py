"""Runtime project generation tests.

Covers tag→SHA resolution, repo-scheme preservation, and the
canonical pyproject.toml output.
"""

from __future__ import annotations

import shutil
import subprocess
import tomllib
from pathlib import Path
from unittest.mock import patch

import pytest

from cuvis_ai_core.orchestrator.cache_key import (
    CoreSource,
    ResolvedGitPlugin,
    ResolvedLocalPlugin,
)
from cuvis_ai_core.orchestrator.runtime_project import (
    RuntimeProjectError,
    _read_local_package_name,
    build_runtime_pyproject,
    resolve_git_tag,
    resolve_plugin_sources,
)
from cuvis_ai_schemas.plugin import (
    GitPluginSource,
    LocalPluginSource,
    PackagePluginSource,
)

PYPI_CORE = CoreSource(kind="pypi", identity="cuvis-ai-core==0.7.3")

_TORCH_PINS = "cuvis_ai_core.orchestrator.runtime_project.host_torch_pins"
# Bound before the autouse fixture below can patch the module attribute, so the
# tests that exercise the detection itself reach the real implementation.
from cuvis_ai_core.orchestrator.runtime_project import (  # noqa: E402
    host_torch_pins as _real_host_torch_pins,
)


@pytest.fixture(autouse=True)
def no_host_torch():
    """Default every test to a torch-less host.

    The generator mirrors the composing interpreter's torch, so without this the
    output would differ between a CI runner and a developer box and these
    assertions would be about the machine rather than the code. Tests that care
    about torch patch it themselves.
    """
    with patch(_TORCH_PINS, return_value=({}, None)):
        yield


# ---------------------------------------------------------------------------
# resolve_git_tag — git ls-remote behaviour
# ---------------------------------------------------------------------------


def test_resolve_git_tag_picks_peeled_sha_for_annotated_tags():
    raw = (
        "1111111111111111111111111111111111111111\trefs/tags/v0.1.0\n"
        "2222222222222222222222222222222222222222\trefs/tags/v0.1.0^{}\n"
    )
    with patch(
        "cuvis_ai_core.orchestrator.runtime_project.subprocess.check_output",
        return_value=raw,
    ):
        assert resolve_git_tag("https://example.com/repo.git", "v0.1.0") == "2" * 40


def test_resolve_git_tag_uses_first_line_for_lightweight_tags():
    raw = "3333333333333333333333333333333333333333\trefs/tags/v0.1.0\n"
    with patch(
        "cuvis_ai_core.orchestrator.runtime_project.subprocess.check_output",
        return_value=raw,
    ):
        assert resolve_git_tag("https://example.com/repo.git", "v0.1.0") == "3" * 40


def test_resolve_git_tag_asks_for_the_peeled_ref():
    # An exact ref pattern does not match ``refs/tags/<tag>^{}``: asking for the
    # tag alone lists an annotated tag's object, never the commit it points at.
    raw = "3333333333333333333333333333333333333333\trefs/tags/v0.1.0\n"
    with patch(
        "cuvis_ai_core.orchestrator.runtime_project.subprocess.check_output",
        return_value=raw,
    ) as check_output:
        resolve_git_tag("https://example.com/repo.git", "v0.1.0")
    assert check_output.call_args.args[0][-2:] == [
        "refs/tags/v0.1.0",
        "refs/tags/v0.1.0^{}",
    ]


def _git(cwd: Path, *args: str) -> str:
    """Run git in ``cwd`` with a throwaway identity and no signing."""
    config = [
        "-c",
        "user.name=test",
        "-c",
        "user.email=test@example.com",
        "-c",
        "commit.gpgsign=false",
        "-c",
        "tag.gpgsign=false",
    ]
    return subprocess.check_output(["git", *config, *args], cwd=cwd, text=True).strip()


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not on PATH")
def test_resolve_git_tag_returns_the_commit_of_a_real_annotated_tag(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "README.md").write_text("plugin\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-q", "-m", "initial")
    _git(repo, "tag", "-a", "v1.0.0", "-m", "annotated")
    _git(repo, "tag", "v1.0.1")
    commit = _git(repo, "rev-parse", "HEAD")
    # The annotated tag is an object of its own; its sha is not the commit.
    assert _git(repo, "rev-parse", "v1.0.0") != commit

    assert resolve_git_tag(str(repo), "v1.0.0") == commit
    assert resolve_git_tag(str(repo), "v1.0.1") == commit


def test_resolve_git_tag_rejects_missing_tag():
    with patch(
        "cuvis_ai_core.orchestrator.runtime_project.subprocess.check_output",
        return_value="",
    ):
        with pytest.raises(RuntimeProjectError, match="not found"):
            resolve_git_tag("https://example.com/repo.git", "main")


def test_resolve_git_tag_surfaces_subprocess_failure():
    import subprocess as _sp

    with patch(
        "cuvis_ai_core.orchestrator.runtime_project.subprocess.check_output",
        side_effect=_sp.CalledProcessError(
            returncode=128, cmd=["git", "ls-remote"], stderr="auth failed"
        ),
    ):
        with pytest.raises(RuntimeProjectError, match="auth failed"):
            resolve_git_tag("https://example.com/repo.git", "v0.1.0")


def test_resolve_git_tag_names_git_when_missing():
    # A machine without git raises FileNotFoundError from subprocess; the
    # translated error must name the tool instead of leaking [WinError 2].
    with patch(
        "cuvis_ai_core.orchestrator.runtime_project.subprocess.check_output",
        side_effect=FileNotFoundError(2, "No such file or directory"),
    ):
        with pytest.raises(RuntimeProjectError, match="'git' was not found"):
            resolve_git_tag("https://example.com/repo.git", "v0.1.0")


# ---------------------------------------------------------------------------
# resolve_plugin_sources — git + local end-to-end
# ---------------------------------------------------------------------------


def test_resolve_plugin_sources_resolves_git_tag_and_sorts_by_name(tmp_path: Path):
    configs = {
        "z_plugin": GitPluginSource(
            name="z_plugin",
            repo="https://example.com/z.git",
            tag="v0.1.0",
            capabilities=[{"class_name": "z.Node"}],
        ),
        "a_plugin": GitPluginSource(
            name="a_plugin",
            repo="https://example.com/a.git",
            tag="v0.2.0",
            capabilities=[{"class_name": "a.Node"}],
        ),
    }
    with patch(
        "cuvis_ai_core.orchestrator.runtime_project.resolve_git_tag",
        side_effect=lambda repo, tag: ("a" * 40) if "a.git" in repo else ("z" * 40),
    ):
        resolved = resolve_plugin_sources(configs)
    assert [p.name for p in resolved] == ["a_plugin", "z_plugin"]
    assert isinstance(resolved[0], ResolvedGitPlugin)
    assert resolved[0].sha == "a" * 40
    assert resolved[1].sha == "z" * 40


def test_resolve_plugin_sources_stamps_local_provenance(tmp_path: Path):
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text("[project]\nname = 'x'\n", encoding="utf-8")
    configs = {
        "my_local": LocalPluginSource(
            name="my_local",
            path=str(tmp_path),
            capabilities=[{"class_name": "x.Node"}],
        )
    }
    with patch(
        "cuvis_ai_core.orchestrator.runtime_project.local_plugin_provenance",
        return_value=("hash_x", "deadbeef", False),
    ):
        resolved = resolve_plugin_sources(configs)
    assert len(resolved) == 1
    p = resolved[0]
    assert isinstance(p, ResolvedLocalPlugin)
    assert p.pyproject_sha256 == "hash_x"
    assert p.git_head == "deadbeef"
    assert p.dirty is False


def test_resolve_plugin_sources_refuses_a_package_source():
    config = PackagePluginSource(
        name="closed_plugin",
        package_name="cuvis-ai-closed-samples",
        version="==0.1.0",
        index="cubert-closed",
        capabilities=[{"class_name": "closed.Node", "hparams": {}}],
    )
    with pytest.raises(RuntimeProjectError) as excinfo:
        resolve_plugin_sources({"closed_plugin": config})
    message = str(excinfo.value)
    assert "closed_plugin" in message
    assert "cuvis-ai-closed-samples" in message
    assert "cubert-closed" in message


def test_resolve_plugin_sources_leaves_git_and_local_unaffected(tmp_path: Path):
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text("[project]\nname = 'x'\n", encoding="utf-8")
    configs = {
        "git_plugin": GitPluginSource(
            name="git_plugin",
            repo="https://example.com/g.git",
            tag="v1.0.0",
            capabilities=[{"class_name": "g.Node"}],
        ),
        "local_plugin": LocalPluginSource(
            name="local_plugin",
            path=str(tmp_path),
            capabilities=[{"class_name": "x.Node"}],
        ),
    }
    with (
        patch(
            "cuvis_ai_core.orchestrator.runtime_project.resolve_git_tag",
            return_value="a" * 40,
        ),
        patch(
            "cuvis_ai_core.orchestrator.runtime_project.local_plugin_provenance",
            return_value=("hash_x", "deadbeef", False),
        ),
    ):
        resolved = resolve_plugin_sources(configs)
    assert [p.name for p in resolved] == ["git_plugin", "local_plugin"]
    assert isinstance(resolved[0], ResolvedGitPlugin)
    assert isinstance(resolved[1], ResolvedLocalPlugin)


# ---------------------------------------------------------------------------
# build_runtime_pyproject — canonical TOML output
# ---------------------------------------------------------------------------


def test_build_runtime_pyproject_pypi_core_no_source_block():
    plugins = (
        ResolvedGitPlugin(
            name="cuvis_ai_detr",
            repo="https://github.com/cubert/cuvis-ai-detr.git",
            sha="a" * 40,
            tag="v0.1.0",
        ),
    )
    content = build_runtime_pyproject(
        core_source=PYPI_CORE,
        plugins=plugins,
        python_requires=">=3.11,<3.14",
    )
    doc = tomllib.loads(content)
    assert doc["project"]["name"] == "cuvis-ai-runtime-project"
    assert doc["project"]["requires-python"] == ">=3.11,<3.14"
    assert doc["project"]["dependencies"] == [
        "cuvis-ai-core==0.7.3",
        "cuvis_ai_detr",
    ]
    sources = doc["tool"]["uv"]["sources"]
    assert "cuvis-ai-core" not in sources  # pypi pin needs no source override
    assert sources["cuvis_ai_detr"] == {
        "git": "https://github.com/cubert/cuvis-ai-detr.git",
        "rev": "a" * 40,
    }


def test_build_runtime_pyproject_local_core_uses_path_source():
    local_core = CoreSource(kind="local", identity="/abs/path/to/cuvis-ai-core")
    content = build_runtime_pyproject(
        core_source=local_core,
        plugins=(),
        python_requires=">=3.11,<3.14",
    )
    doc = tomllib.loads(content)
    assert doc["project"]["dependencies"] == ["cuvis-ai-core"]
    assert doc["tool"]["uv"]["sources"]["cuvis-ai-core"] == {
        "path": "/abs/path/to/cuvis-ai-core",
        "editable": True,
    }


def test_build_runtime_pyproject_git_core_supports_ssh_url():
    content = build_runtime_pyproject(
        core_source=CoreSource(
            kind="git",
            identity="ssh://git@github.com/org/cuvis-ai-core.git@" + "a" * 40,
        ),
        plugins=(),
        python_requires=">=3.11,<3.14",
    )

    doc = tomllib.loads(content)

    assert doc["tool"]["uv"]["sources"]["cuvis-ai-core"] == {
        "git": "ssh://git@github.com/org/cuvis-ai-core.git",
        "rev": "a" * 40,
    }


def test_build_runtime_pyproject_ssh_plugin_normalised_to_ssh_url():
    plugins = (
        ResolvedGitPlugin(
            name="private_plugin",
            repo="git@gitlab.com:org/repo.git",
            sha="b" * 40,
            tag="v1.0",
        ),
    )
    content = build_runtime_pyproject(
        core_source=PYPI_CORE,
        plugins=plugins,
        python_requires=">=3.11,<3.14",
    )
    doc = tomllib.loads(content)
    assert doc["tool"]["uv"]["sources"]["private_plugin"] == {
        "git": "ssh://git@gitlab.com/org/repo.git",
        "rev": "b" * 40,
    }


def test_build_runtime_pyproject_local_plugin_uses_editable_path(tmp_path: Path):
    """Local plugins are pinned by their real [project] name, NOT the
    manifest key, so uv's metadata check passes when the manifest key
    differs from the actual package name."""
    plugin = ResolvedLocalPlugin(
        name="local_p",
        path=tmp_path,
        package_name="real-package-name",
        pyproject_sha256="x" * 64,
        git_head=None,
        dirty=True,
    )
    content = build_runtime_pyproject(
        core_source=PYPI_CORE,
        plugins=(plugin,),
        python_requires=">=3.11,<3.14",
    )
    doc = tomllib.loads(content)
    assert "real-package-name" in doc["project"]["dependencies"]
    assert "local_p" not in doc["project"]["dependencies"]
    assert doc["tool"]["uv"]["sources"]["real-package-name"] == {
        "path": str(tmp_path),
        "editable": True,
    }
    assert "local_p" not in doc["tool"]["uv"]["sources"]


def test_build_runtime_pyproject_pins_resolution_to_host_platform():
    """The generated project declares the composing host as a required
    environment so uv resolves a wheel that exists for it (e.g. on Windows
    it backtracks cuvis-il to a version with a win_amd64 wheel)."""
    import sys

    content = build_runtime_pyproject(
        core_source=PYPI_CORE,
        plugins=(),
        python_requires=">=3.11,<3.14",
    )
    doc = tomllib.loads(content)
    assert doc["tool"]["uv"]["required-environments"] == [
        f"sys_platform == '{sys.platform}'"
    ]


def test_build_runtime_pyproject_is_byte_stable_for_same_input(tmp_path: Path):
    plugins = (
        ResolvedGitPlugin(
            name="a",
            repo="https://example.com/a.git",
            sha="a" * 40,
            tag="v1",
        ),
        ResolvedGitPlugin(
            name="b",
            repo="https://example.com/b.git",
            sha="b" * 40,
            tag="v2",
        ),
    )
    a = build_runtime_pyproject(
        core_source=PYPI_CORE, plugins=plugins, python_requires=">=3.11,<3.14"
    )
    b = build_runtime_pyproject(
        core_source=PYPI_CORE, plugins=plugins, python_requires=">=3.11,<3.14"
    )
    assert a == b


# ---------------------------------------------------------------------------
# torch mirroring - the child must not silently resolve CPU wheels from PyPI
# ---------------------------------------------------------------------------


def _pyproject_with_torch(versions, tag):
    with patch(_TORCH_PINS, return_value=(versions, tag)):
        return tomllib.loads(
            build_runtime_pyproject(
                core_source=PYPI_CORE, plugins=(), python_requires=">=3.11,<3.14"
            )
        )


def test_build_runtime_pyproject_mirrors_host_cuda_torch():
    """Exact pins AND an explicit index: uv applies index pins only to direct
    dependencies, so declaring one without the other silently does nothing."""
    doc = _pyproject_with_torch(
        {"torch": "2.11.0+cu128", "torchvision": "0.26.0+cu128"}, "cu128"
    )
    assert doc["project"]["dependencies"] == [
        "cuvis-ai-core==0.7.3",
        "torch==2.11.0+cu128",
        "torchvision==0.26.0+cu128",
    ]
    assert doc["tool"]["uv"]["index"] == [
        {
            "name": "pytorch-cu128",
            "url": "https://download.pytorch.org/whl/cu128",
            "explicit": True,
        }
    ]
    sources = doc["tool"]["uv"]["sources"]
    assert sources["torch"] == {"index": "pytorch-cu128"}
    assert sources["torchvision"] == {"index": "pytorch-cu128"}


def test_build_runtime_pyproject_mirrors_host_cpu_torch():
    doc = _pyproject_with_torch({"torch": "2.13.0+cpu"}, "cpu")
    assert "torch==2.13.0+cpu" in doc["project"]["dependencies"]
    assert doc["tool"]["uv"]["index"][0]["url"] == (
        "https://download.pytorch.org/whl/cpu"
    )
    assert "torchvision" not in doc["tool"]["uv"]["sources"]


def test_build_runtime_pyproject_pins_plain_torch_without_naming_an_index():
    """A PyPI-sourced torch has no local tag, so there is no index to name -
    but the version is still pinned so the child matches the parent."""
    doc = _pyproject_with_torch({"torch": "2.13.0"}, None)
    assert "torch==2.13.0" in doc["project"]["dependencies"]
    assert "index" not in doc["tool"]["uv"]
    assert "torch" not in doc["tool"]["uv"].get("sources", {})


def test_build_runtime_pyproject_omits_torch_when_host_has_none():
    doc = _pyproject_with_torch({}, None)
    assert doc["project"]["dependencies"] == ["cuvis-ai-core==0.7.3"]
    assert "index" not in doc["tool"]["uv"]


_ONNX_PLUGIN = ResolvedGitPlugin(
    name="cuvis_ai_onnx",
    repo="https://github.com/cubert-hyperspectral/cuvis-ai.git",
    sha="c" * 40,
    tag="v0.20.0",
    package_name="cuvis-ai",
    extras=("onnx",),
)
_ORT_INDEX = {
    "name": "onnxruntime-cuda-12",
    "url": (
        "https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/"
        "onnxruntime-cuda-12/pypi/simple/"
    ),
    "explicit": True,
}


def _pyproject_with_torch_and_plugins(versions, tag, plugins):
    with patch(_TORCH_PINS, return_value=(versions, tag)):
        return tomllib.loads(
            build_runtime_pyproject(
                core_source=PYPI_CORE, plugins=plugins, python_requires=">=3.11,<3.14"
            )
        )


def test_an_onnx_extra_on_a_cuda_12_host_takes_onnxruntime_from_the_cuda_12_feed():
    """PyPI builds onnxruntime-gpu with CUDA 13 from 1.27 on. A plugin's ``onnx`` extra
    pulls it in transitively, where an index pin would not apply, so the child names it
    as a direct dependency from ONNX Runtime's CUDA 12 feed when the host torch is cu12x."""
    doc = _pyproject_with_torch_and_plugins(
        {"torch": "2.11.0+cu128", "torchvision": "0.26.0+cu128"},
        "cu128",
        (_ONNX_PLUGIN,),
    )

    assert "onnxruntime-gpu" in doc["project"]["dependencies"]
    assert _ORT_INDEX in doc["tool"]["uv"]["index"]
    assert doc["tool"]["uv"]["sources"]["onnxruntime-gpu"] == {
        "index": "onnxruntime-cuda-12"
    }


def test_a_cuda_13_host_keeps_onnxruntime_from_pypi():
    doc = _pyproject_with_torch_and_plugins(
        {"torch": "2.11.0+cu130", "torchvision": "0.26.0+cu130"},
        "cu130",
        (_ONNX_PLUGIN,),
    )

    assert "onnxruntime-gpu" not in doc["project"]["dependencies"]
    assert _ORT_INDEX not in doc["tool"]["uv"]["index"]
    assert "onnxruntime-gpu" not in doc["tool"]["uv"]["sources"]


def test_without_an_onnx_extra_the_child_names_no_onnxruntime():
    plain = ResolvedGitPlugin(
        name="cuvis_ai_builtin",
        repo="https://github.com/cubert-hyperspectral/cuvis-ai.git",
        sha="c" * 40,
        tag="v0.20.0",
        package_name="cuvis-ai",
    )
    doc = _pyproject_with_torch_and_plugins(
        {"torch": "2.11.0+cu128", "torchvision": "0.26.0+cu128"}, "cu128", (plain,)
    )

    assert "onnxruntime-gpu" not in doc["project"]["dependencies"]
    assert doc["tool"]["uv"]["index"] == [
        {
            "name": "pytorch-cu128",
            "url": "https://download.pytorch.org/whl/cu128",
            "explicit": True,
        }
    ]


def test_host_torch_pins_rejects_unknown_local_tag(monkeypatch):
    """An unrecognised local segment must not be interpolated into an index URL."""
    from cuvis_ai_core.orchestrator import runtime_project

    monkeypatch.setattr(
        runtime_project, "version", lambda name: "2.11.0+nightly20260101"
    )
    _real_host_torch_pins.cache_clear()
    try:
        versions, tag = _real_host_torch_pins()
    finally:
        _real_host_torch_pins.cache_clear()
    assert versions["torch"] == "2.11.0+nightly20260101"
    assert tag is None


def test_host_torch_pins_names_no_index_for_mismatched_flavours(monkeypatch):
    """torch+cu128 beside torchvision+cpu is not a coherent host; pin, do not guess."""
    from cuvis_ai_core.orchestrator import runtime_project

    installed = {"torch": "2.11.0+cu128", "torchvision": "0.26.0+cpu"}
    monkeypatch.setattr(runtime_project, "version", lambda name: installed[name])
    _real_host_torch_pins.cache_clear()
    try:
        _, tag = _real_host_torch_pins()
    finally:
        _real_host_torch_pins.cache_clear()
    assert tag is None


# ---------------------------------------------------------------------------
# _read_local_package_name — local plugin pyproject inspection
# ---------------------------------------------------------------------------


def test_read_local_package_name_returns_project_name(tmp_path: Path):
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "real-package"\nversion = "0.1.0"\n',
        encoding="utf-8",
    )
    assert _read_local_package_name(tmp_path, manifest_key="logical") == "real-package"


def test_read_local_package_name_missing_pyproject_raises(tmp_path: Path):
    with pytest.raises(RuntimeProjectError, match="has no pyproject.toml"):
        _read_local_package_name(tmp_path, manifest_key="logical")


def test_read_local_package_name_missing_project_name_raises(tmp_path: Path):
    (tmp_path / "pyproject.toml").write_text(
        '[build-system]\nrequires = ["setuptools"]\n', encoding="utf-8"
    )
    with pytest.raises(RuntimeProjectError, match="declares no '\\[project\\] name'"):
        _read_local_package_name(tmp_path, manifest_key="logical")


def test_resolve_plugin_sources_reads_local_package_name(tmp_path: Path):
    """The package_name field must come from the plugin's pyproject,
    not the manifest key — this is what fixes the
    'Package metadata name X does not match given name Y' failure
    when the manifest groups several classes under a logical name.
    """
    plugin_dir = tmp_path / "plugin-checkout"
    plugin_dir.mkdir()
    (plugin_dir / "pyproject.toml").write_text(
        '[project]\nname = "actual-package"\nversion = "0.0.1"\n',
        encoding="utf-8",
    )

    config = LocalPluginSource(
        name="manifest_key_only",
        path=str(plugin_dir),
        capabilities=[{"class_name": "actual.module.Foo"}],
    )
    resolved = resolve_plugin_sources({"manifest_key_only": config})

    assert len(resolved) == 1
    plugin = resolved[0]
    assert isinstance(plugin, ResolvedLocalPlugin)
    assert plugin.name == "manifest_key_only"
    assert plugin.package_name == "actual-package"
