"""Tests for external datasets: registry rules, license gate, download, unpacking, CLI.

Downloads run over real HTTP against a server on 127.0.0.1 that serves bytes from
memory, answers Range requests and can be told to misbehave. No test leaves the machine.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import socket
import stat
import tarfile
import threading
import urllib.request
import zipfile
from dataclasses import replace
from email.message import Message
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.response import addinfourl

import pytest
from click.testing import CliRunner

from cuvis_ai_core.data import _provisioning as prov
from cuvis_ai_core.data._datasets_cli import build_cli
from cuvis_ai_core.data._external_datasets import ExternalDatasetSpec, ExternalFile
from cuvis_ai_core.data.public_datasets import (
    DATASETS,
    MARKER_NAME,
    DatasetError,
    PublicDatasets,
)

DSPEC_KEYS = {
    "name",
    "display_name",
    "summary",
    "repo_id",
    "target_dir",
    "revision",
    "size_bytes",
    "file_count",
    "license",
    "tags",
    "camera",
    "description",
    "aliases",
}
"""The row of ``dataset list --json`` an installed CUVIS.NEXT reads."""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_file(url: str, path: str, data: bytes, **kwargs) -> ExternalFile:
    return ExternalFile(
        url=url, path=path, size_bytes=len(data), sha256=sha256(data), **kwargs
    )


def make_spec(*files: ExternalFile, **overrides) -> ExternalDatasetSpec:
    """An external dataset that may be used commercially, unless overridden."""
    fields = {
        "name": "Mango_Dry_Matter",
        "display_name": "Mango dry matter",
        "summary": "Spectra of mangos with dry matter values",
        "description": "Test entry.",
        "tags": ("Regression",),
        "aliases": ("mango",),
        "title": "Mango spectra and dry matter",
        "authors": ("A. Author", "B. Author"),
        "dois": ("10.1234/mango", "10.1234/mango-part-2"),
        "citation": "Author, A. and Author, B. (2020). Mango spectra and dry matter.",
        "landing_page": "https://data.example.org/mango",
        "version": "1",
        "license": "CC-BY-4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "files": files,
    }
    return ExternalDatasetSpec(**{**fields, **overrides})


@pytest.fixture
def register(monkeypatch):
    """Put external datasets into the registry for one test."""

    def _register(*specs: ExternalDatasetSpec) -> None:
        monkeypatch.setattr(PublicDatasets, "EXTERNAL_DATASETS", specs)

    return _register


def run_cli(*args: str):
    return CliRunner().invoke(build_cli(), list(args))


def validate(schema: str, payload) -> None:
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.Draft202012Validator(prov.load_schema(schema)).validate(payload)


# ----------------------------------------------------------------------------
# What installed CUVIS.NEXT versions read stays as it is
# ----------------------------------------------------------------------------


def test_external_rows_stay_out_of_the_default_json(tmp_path, register):
    """CUVIS.NEXT drops the whole list on one row without repo_id or revision."""
    list_before = run_cli("list", "--json").stdout
    status_args = ("status", "--data-dir", str(tmp_path), "--json")
    status_before = run_cli(*status_args).stdout

    register(make_spec(make_file("https://data.example.org/m.csv", "m.csv", b"x")))

    assert run_cli("list", "--json").stdout == list_before
    assert run_cli(*status_args).stdout == status_before
    payload = json.loads(list_before)
    assert set(payload) == {"schema_version", "tags", "cameras", "datasets"}
    assert payload["schema_version"] == 1
    assert len(payload["datasets"]) == 7
    for row in payload["datasets"]:
        assert set(row) == DSPEC_KEYS
        for field in ("name", "repo_id", "target_dir", "revision"):
            assert row[field], (row["name"], field)


def test_list_specs_stays_hugging_face_only(register):
    """cuvis-ai builds its docs from this list and needs a camera on every row."""
    external = make_spec(make_file("https://data.example.org/m.csv", "m.csv", b"x"))
    register(external)
    assert PublicDatasets.list_specs() == list(DATASETS)
    assert PublicDatasets.list_external_specs() == [external]
    assert PublicDatasets.get_spec("mango-dry-matter") is external
    assert PublicDatasets.get_spec("MANGO") is external


# ----------------------------------------------------------------------------
# Registry rules
# ----------------------------------------------------------------------------


def registry_problems(specs) -> list[str]:
    """What is wrong with a table of external datasets, next to the Hugging Face one."""
    problems = []
    keys = [
        key
        for spec in (*DATASETS, *specs)
        for key in {k.replace("-", "_").lower() for k in (spec.name, *spec.aliases)}
    ]
    folders = [spec.target_dir.lower() for spec in (*DATASETS, *specs)]
    problems += [
        f"name used twice: {k}" for k in sorted(set(keys)) if keys.count(k) > 1
    ]
    problems += [
        f"folder used twice: {f}" for f in sorted(set(folders)) if folders.count(f) > 1
    ]
    for spec in specs:
        if not (spec.title and spec.authors and spec.citation and spec.tags):
            problems.append(f"{spec.name}: title, authors, citation or tags missing")
        if len(spec.summary) > 60:
            problems.append(f"{spec.name}: summary too long")
        if (spec.license is None) != (spec.license_url is None):
            problems.append(f"{spec.name}: license and license_url go together")
        urls = [spec.landing_page, *(f.url for f in spec.files)]
        if spec.license_url:
            urls.append(spec.license_url)
        problems += [
            f"{spec.name}: not https: {u}" for u in urls if not u.startswith("https://")
        ]
        paths = [file.path.lower() for file in spec.files if not file.unpacked_bytes]
        problems += [
            f"{spec.name}: path used twice: {p}"
            for p in sorted(set(paths))
            if paths.count(p) > 1
        ]
        for file in spec.files:
            parts = file.path.split("/")
            if file.path != "." and (
                set(file.path) & set(":\\")
                or any(not p or p[-1] in ". " for p in parts)
            ):
                problems.append(f"{spec.name}: path not relative: {file.path}")
            if file.path.casefold().startswith((MARKER_NAME, ".download")):
                problems.append(f"{spec.name}: name is ours: {file.path}")
            if file.unpacked_bytes == 0:
                problems.append(f"{spec.name}: {file.path} unpacks to nothing")
            if not re.fullmatch(r"[0-9a-f]{64}", file.sha256) or file.size_bytes < 1:
                problems.append(f"{spec.name}: size or sha256 of {file.path}")
    return problems


def test_the_shipped_table_follows_the_rules():
    assert registry_problems(PublicDatasets.list_external_specs()) == []


def test_the_rules_find_a_bad_row():
    good = make_file("https://data.example.org/m.csv", "m.csv", b"x")
    assert registry_problems([make_spec(good)]) == []
    taken = make_spec(good, name="lentils", aliases=())
    assert registry_problems([taken]) == [
        "name used twice: lentils",
        "folder used twice: lentils",
    ]
    alias_taken = make_spec(good, aliases=("Blood-Perfusion",))
    assert registry_problems([alias_taken]) == ["name used twice: blood_perfusion"]
    outside = make_file("http://data.example.org/m.csv", "../m.csv", b"x")
    assert len(registry_problems([make_spec(outside)])) == 2
    rooted = make_file("https://data.example.org/m.csv", "\\m.csv", b"x")
    assert len(registry_problems([make_spec(rooted)])) == 1
    twice = make_spec(good, make_file("https://data.example.org/n", "M.csv", b"y"))
    assert registry_problems([twice]) == ["Mango_Dry_Matter: path used twice: m.csv"]


def test_only_a_known_license_counts_as_commercial_use():
    assert make_spec(license="CC-BY-4.0").commercial_use
    assert not make_spec(license="CC-BY-NC-4.0").commercial_use
    assert not make_spec(license="CC-BY-SA-4.0").commercial_use
    assert not make_spec(license=None).commercial_use


def test_the_revision_follows_the_pinned_contents_not_the_address():
    old = make_spec(make_file("https://a.example.org/m.csv", "m.csv", b"x"))
    moved = make_spec(make_file("https://b.example.org/m.csv", "m.csv", b"x"))
    changed = make_spec(make_file("https://a.example.org/m.csv", "m.csv", b"y"))
    assert re.fullmatch(r"[0-9a-f]{40}", old.revision)
    assert old.revision == moved.revision != changed.revision


# ----------------------------------------------------------------------------
# Listing
# ----------------------------------------------------------------------------

FREE = make_spec(make_file("https://data.example.org/m.csv", "m.csv", b"x" * 2048))
NON_COMMERCIAL = make_spec(
    make_file("https://erda.example.org/b.zip", "b.zip", b"y"),
    name="Barley",
    aliases=(),
    license="CC-BY-NC-4.0",
    license_url="https://creativecommons.org/licenses/by-nc/4.0/",
)
LINK_ONLY = make_spec(name="Wheat", aliases=(), license=None, license_url=None)


def test_the_text_list_shows_how_each_external_dataset_can_be_used(register):
    without = run_cli("list").stdout
    register(FREE, NON_COMMERCIAL, LINK_ONLY)
    listed = run_cli("list").stdout
    assert listed.startswith(without)
    block = listed[len(without) :]
    lines = {line.split()[0]: line for line in block.splitlines() if line.strip()}
    assert "CC-BY-4.0" in lines["Mango_Dry_Matter"]
    assert "2.0 KiB" in lines["Mango_Dry_Matter"]
    assert "free to use" in lines["Mango_Dry_Matter"]
    assert "needs --accept-license" in lines["Barley"]
    assert "none found" in lines["Wheat"] and "link only" in lines["Wheat"]


def test_the_verbose_list_credits_the_authors(register):
    register(FREE)
    listed = run_cli("list", "-v").stdout
    for credit in (
        FREE.title,
        "A. Author, B. Author",
        FREE.citation,
        "https://doi.org/10.1234/mango, https://doi.org/10.1234/mango-part-2",
        FREE.license_url,
        FREE.landing_page,
    ):
        assert credit in listed


def test_the_external_flag_adds_the_rows_under_their_own_key(register):
    register(FREE, LINK_ONLY)
    default = json.loads(run_cli("list", "--json").stdout)
    payload = json.loads(run_cli("list", "--json", "--external").stdout)
    validate("dataset_list", payload)
    rows = payload.pop("external_datasets")
    assert payload == default
    assert [r["name"] for r in rows] == ["Mango_Dry_Matter", "Wheat"]
    assert rows[0]["authors"] == ["A. Author", "B. Author"]
    assert rows[0]["license"] == "CC-BY-4.0" and rows[0]["commercial_use"] is True
    assert rows[0]["files"][0]["url"] == "https://data.example.org/m.csv"
    assert rows[1]["license"] is None and rows[1]["link_only"] is True


# ----------------------------------------------------------------------------
# Download
# ----------------------------------------------------------------------------


class Host:
    """A dataset host on 127.0.0.1: serves ``files`` and records the requests."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.redirects: dict[str, str] = {}
        self.requests: list[tuple[str, str | None]] = []
        self.user_agents: set[str] = set()
        self.cut_after: int | None = None  # body bytes sent before the line drops
        self.raw_body: bytes | None = None  # sent as a chunked answer, as it stands
        # How a Range request is answered: or "200" (ignored), "416", "wrong offset",
        # "short" (a part of the rest);
        # "unasked" sends a 206 for a plain request.
        self.range_answer = "206"
        self.announce_length = True
        host = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                host.answer(self)

            def log_message(self, *args) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def add(self, name: str, data: bytes, path: str | None = None, **kwargs):
        """Serve ``data`` as ``name`` and return its pinned registry entry."""
        self.files[f"/{name}"] = data
        return make_file(f"{self.base}/{name}", path or name, data, **kwargs)

    def answer(self, request: BaseHTTPRequestHandler) -> None:
        wanted = request.headers.get("Range")
        self.requests.append((request.path, wanted))
        self.user_agents.add(request.headers["User-Agent"])
        if request.path in self.redirects:
            request.send_response(302)
            request.send_header("Location", self.redirects[request.path])
            request.send_header("Content-Length", str(10**12))
            request.end_headers()
            request.wfile.write(b"moved")
            return
        if self.raw_body is not None:
            request.send_response(200)
            request.send_header("Transfer-Encoding", "chunked")
            request.end_headers()
            with contextlib.suppress(OSError):  # the client hangs up early
                request.wfile.write(self.raw_body)
            return
        data = self.files.get(request.path)
        if data is None:
            request.send_error(404)
            return
        start = int(wanted.removeprefix("bytes=").rstrip("-")) if wanted else 0
        if wanted and self.range_answer == "416":
            request.send_error(416)
            return
        if (wanted and self.range_answer != "200") or self.range_answer == "unasked":
            shown = start + (self.range_answer in ("wrong offset", "unasked"))
            end = shown + 100 if self.range_answer == "short" else len(data)
            body = data[shown:end] if wanted else data
            request.send_response(206)
            request.send_header("Content-Range", f"bytes {shown}-{end - 1}/{len(data)}")
        else:
            body = data
            request.send_response(200)
        if self.announce_length:
            request.send_header("Content-Length", str(len(body)))
        request.end_headers()
        request.wfile.write(body[: self.cut_after])


@pytest.fixture
def host():
    host = Host()
    thread = threading.Thread(target=host.server.serve_forever, args=(0.01,))
    thread.start()
    yield host
    host.server.shutdown()
    host.server.server_close()
    thread.join()


class Recorder(prov.ProgressEmitter):
    def __init__(self) -> None:
        super().__init__(enabled=True)
        self.events: list[dict] = []

    def _write(self, event: dict) -> None:
        self.events.append(event)


CSV = b"id,dm,700,710\n" + b"1,15.2,0.1,0.2\n" * 400


def state(data_dir: Path, name: str = "mango") -> str:
    return PublicDatasets.status(name, data_dir).state


def tree(folder: Path) -> dict[str, bytes]:
    """Every file of a dataset folder except the marker."""
    return {
        p.relative_to(folder).as_posix(): p.read_bytes()
        for p in folder.rglob("*")
        if p.is_file() and p.name != MARKER_NAME
    }


def test_download_places_the_files_and_credits_the_authors(
    tmp_path, host, register, capsys
):
    spec = make_spec(
        host.add("m.csv", CSV), host.add("r.txt", b"read me", "docs/r.txt")
    )
    register(spec)
    assert state(tmp_path) == "absent"
    result = PublicDatasets.download("mango", tmp_path)
    folder = tmp_path / "Mango_Dry_Matter"
    assert result.path == folder and result.stale_files == ()
    assert tree(folder) == {"m.csv": CSV, "docs/r.txt": b"read me"}
    assert state(tmp_path) == "present"
    out, err = capsys.readouterr()
    assert out == ""
    assert spec.license in err and spec.license_url in err and spec.citation in err

    marker = json.loads((folder / MARKER_NAME).read_text(encoding="utf-8"))
    assert marker["state"] == "complete" and marker["revision"] == spec.revision
    assert marker["dataset"] == spec.name and marker["origin"] == spec.landing_page
    assert marker["license"] == "CC-BY-4.0" and marker["citation"] == spec.citation
    assert "repo_id" not in marker
    assert {f["path"]: f["size_bytes"] for f in marker["files"]} == {
        "docs/r.txt": 7,
        "m.csv": len(CSV),
    }
    # The host sees a named client: some hosts refuse an anonymous one.
    assert all(ua.startswith("cuvis-ai-core/") for ua in host.user_agents)

    asked = len(host.requests)
    PublicDatasets.download("mango", tmp_path)
    assert len(host.requests) == asked


def test_a_redirect_to_a_storage_host_is_followed(tmp_path, host, register):
    """The page that comes with the redirect is not read, however long it claims to be."""
    file = host.add("stored.csv", CSV)
    host.redirects["/m.csv"] = f"{host.base}/stored.csv"
    register(make_spec(replace(file, url=f"{host.base}/m.csv", path="m.csv")))
    PublicDatasets.download("mango", tmp_path)
    assert tree(tmp_path / "Mango_Dry_Matter") == {"m.csv": CSV}


def test_a_redirect_from_https_to_http_is_refused(
    tmp_path, host, register, monkeypatch
):
    """The TLS side is faked at the socket layer; the target is the real host."""

    def https_open(self, request):
        headers = Message()
        headers["Location"] = f"{host.base}/m.csv"
        response = addinfourl(io.BytesIO(), headers, request.full_url, code=302)
        response.msg = "Found"
        return response

    monkeypatch.setattr(urllib.request.HTTPSHandler, "https_open", https_open)
    file = host.add("m.csv", CSV)
    register(make_spec(replace(file, url="https://data.example.org/m.csv")))
    with pytest.raises(DatasetError, match="redirects from https to http"):
        PublicDatasets.download("mango", tmp_path)
    assert host.requests == []


@pytest.mark.parametrize("range_answer", ["206", "200", "416", "wrong offset", "short"])
def test_a_cut_download_is_reported_and_continued(
    tmp_path, host, register, range_answer
):
    register(make_spec(host.add("m.csv", CSV)))
    host.cut_after = 1000
    with pytest.raises(DatasetError, match=f"after 1000 of {len(CSV)} bytes"):
        PublicDatasets.download("mango", tmp_path)
    assert state(tmp_path) == "incomplete"

    host.cut_after, host.range_answer = None, range_answer
    PublicDatasets.download("mango", tmp_path)
    assert host.requests[1] == ("/m.csv", "bytes=1000-")
    assert tree(tmp_path / "Mango_Dry_Matter") == {"m.csv": CSV}
    assert state(tmp_path) == "present"


def test_a_partial_answer_nobody_asked_for_does_not_loop(tmp_path, host, register):
    register(make_spec(host.add("m.csv", CSV)))
    host.range_answer = "unasked"
    PublicDatasets.download("mango", tmp_path)
    assert host.requests == [("/m.csv", None)]


@pytest.mark.parametrize("range_answer", ["206", "200"])
def test_a_hard_linked_partial_file_is_not_written_to(
    tmp_path, host, register, range_answer
):
    """A backup tool may keep a hard link to it."""
    register(make_spec(host.add("m.csv", CSV)))
    host.cut_after = 1000
    with pytest.raises(DatasetError):
        PublicDatasets.download("mango", tmp_path / "data")
    (partial,) = (tmp_path / "data" / "Mango_Dry_Matter" / ".download").iterdir()
    os.link(partial, tmp_path / "backup")
    host.cut_after, host.range_answer = None, range_answer
    PublicDatasets.download("mango", tmp_path / "data")
    assert (tmp_path / "backup").read_bytes() == CSV[:1000]
    assert tree(tmp_path / "data" / "Mango_Dry_Matter") == {"m.csv": CSV}


def test_an_empty_hard_linked_partial_file_is_not_written_to(tmp_path, host, register):
    register(make_spec(host.add("m.csv", CSV)))
    host.cut_after = 0
    with pytest.raises(DatasetError, match="ended after 0 of"):
        PublicDatasets.download("mango", tmp_path / "data")
    (partial,) = (tmp_path / "data" / "Mango_Dry_Matter" / ".download").iterdir()
    os.link(partial, tmp_path / "backup")
    host.cut_after = None
    PublicDatasets.download("mango", tmp_path / "data")
    assert (tmp_path / "backup").read_bytes() == b""
    assert tree(tmp_path / "data" / "Mango_Dry_Matter") == {"m.csv": CSV}


def test_a_negative_chunk_length_does_not_fill_the_memory(tmp_path, host, register):
    """``read`` takes it for "up to the end" and collects the whole answer first."""
    register(make_spec(host.add("m.csv", CSV)))
    host.raw_body = b"-1\r\n" + bytes(8 << 20)
    with pytest.raises(DatasetError, match=r"sends (\d+) bytes instead of") as error:
        PublicDatasets.download("mango", tmp_path)
    assert int(re.search(r"sends (\d+) bytes", str(error.value)).group(1)) < 1 << 20


def test_a_file_that_arrived_complete_is_not_fetched_again(tmp_path, host, register):
    first = host.add("a.csv", CSV)
    missing = make_file(f"{host.base}/b.csv", "b.csv", b"later")
    register(make_spec(first, missing))
    with pytest.raises(DatasetError, match="404.*Manual download: https://data.exa"):
        PublicDatasets.download("mango", tmp_path)
    host.files["/b.csv"] = b"later"
    PublicDatasets.download("mango", tmp_path)
    assert [path for path, _ in host.requests] == ["/a.csv", "/b.csv", "/b.csv"]


@pytest.mark.parametrize("announce_length", [True, False])
@pytest.mark.parametrize(
    ("served", "message"),
    [
        (b"z" * len(CSV), "sha256 mismatch for m.csv"),
        (CSV + b"more", f"instead of the pinned {len(CSV)}"),
        (b"<html>busy</html>", f"17 bytes instead of the pinned {len(CSV)}"),
    ],
    ids=["same size", "longer", "error page"],
)
def test_other_bytes_than_the_pinned_ones_are_refused(
    tmp_path, host, register, served, message, announce_length
):
    register(make_spec(host.add("m.csv", CSV)))
    host.files["/m.csv"], host.announce_length = served, announce_length
    with pytest.raises(DatasetError, match=message):
        PublicDatasets.download("mango", tmp_path)
    folder = tmp_path / "Mango_Dry_Matter"
    assert state(tmp_path) == "incomplete" and tree(folder) == {}
    # Nothing of the wrong file is kept, so the next run can succeed.
    host.files["/m.csv"] = CSV
    PublicDatasets.download("mango", tmp_path)
    assert tree(folder) == {"m.csv": CSV}


def test_an_error_page_does_not_cost_what_arrived_before(tmp_path, host, register):
    """Seen live: a host answered 200 with a page of 395 bytes, a moment later again
    with the file."""
    register(make_spec(host.add("m.csv", CSV)))
    host.cut_after = 1000
    with pytest.raises(DatasetError, match="ended after 1000"):
        PublicDatasets.download("mango", tmp_path)
    host.files["/m.csv"], host.range_answer = b"<html>busy</html>", "200"
    with pytest.raises(DatasetError, match="17 bytes instead of the pinned"):
        PublicDatasets.download("mango", tmp_path)
    host.files["/m.csv"], host.range_answer, host.cut_after = CSV, "206", None
    PublicDatasets.download("mango", tmp_path)
    assert host.requests[-1] == ("/m.csv", "bytes=1000-")
    assert tree(tmp_path / "Mango_Dry_Matter") == {"m.csv": CSV}


def test_the_files_are_on_the_disk_before_the_marker_says_complete(
    tmp_path, host, register, monkeypatch
):
    """The marker is synced, so after a power cut it could be all that is left."""
    archive = zip_of({"b.csv": b"bb"})
    register(
        make_spec(
            host.add("a.csv", CSV), host.add("b.zip", archive, ".", unpacked_bytes=2)
        )
    )
    synced = []
    fsync = os.fsync

    def record(descriptor):
        synced.append(os.fstat(descriptor).st_size)
        fsync(descriptor)

    monkeypatch.setattr(os, "fsync", record)
    PublicDatasets.download("mango", tmp_path)
    folder = tmp_path / "Mango_Dry_Matter"
    marker_size = (folder / MARKER_NAME).stat().st_size
    assert synced[-1] == marker_size
    assert {len(CSV), len(b"bb")} <= set(synced[:-1])


def test_a_host_that_is_gone_is_named(tmp_path, register):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        free_port = probe.getsockname()[1]
    register(make_spec(make_file(f"http://127.0.0.1:{free_port}/m", "m.csv", CSV)))
    with pytest.raises(DatasetError) as error:
        PublicDatasets.download("mango", tmp_path)
    assert "Download of 'Mango_Dry_Matter' (data.example.org) failed" in str(error)
    assert "Manual download: https://data.example.org/mango" in str(error)


def test_a_damaged_folder_fetches_only_the_missing_file(tmp_path, host, register):
    register(make_spec(host.add("a.csv", CSV), host.add("b.csv", b"b")))
    PublicDatasets.download("mango", tmp_path)
    folder = tmp_path / "Mango_Dry_Matter"
    (folder / "b.csv").unlink()
    assert state(tmp_path) == "damaged"
    host.requests.clear()
    PublicDatasets.download("mango", tmp_path)
    assert host.requests == [("/b.csv", None)]
    assert tree(folder) == {"a.csv": CSV, "b.csv": b"b"}
    PublicDatasets.download("mango", tmp_path, force=True)
    assert [path for path, _ in host.requests[1:]] == ["/a.csv", "/b.csv"]


def test_a_new_pin_refreshes_the_folder_and_names_dropped_files(
    tmp_path, host, register
):
    register(make_spec(host.add("a.csv", CSV), host.add("old.csv", b"old")))
    PublicDatasets.download("mango", tmp_path)
    register(make_spec(host.add("a.csv", CSV + b"2,16.0,0.1,0.2\n")))
    assert state(tmp_path) == "outdated"
    result = PublicDatasets.download("mango", tmp_path)
    assert result.stale_files == ("old.csv",)
    assert state(tmp_path) == "present"


KINDS = ("absent", "incomplete", "outdated", "cut refresh", "damaged", "present")


@pytest.mark.parametrize("flag", ["force", "adopt", "prune_stale"])
@pytest.mark.parametrize("kind", KINDS)
def test_every_flag_works_on_every_folder_of_the_dataset(
    tmp_path, host, register, kind, flag
):
    folder = tmp_path / "Mango_Dry_Matter"
    old = host.add("a.csv", CSV)
    if kind in ("absent", "incomplete"):
        register(make_spec(old))
    else:
        register(make_spec(old, host.add("old.csv", b"old")))
        PublicDatasets.download("mango", tmp_path)
    if kind == "outdated":
        register(make_spec(old))
    if kind == "cut refresh":  # its marker has to carry the files of the old revision
        register(make_spec(host.add("a.csv", CSV[::-1])))
    if kind in ("incomplete", "cut refresh"):
        host.cut_after = 1000
        with pytest.raises(DatasetError, match="ended after 1000"):
            PublicDatasets.download("mango", tmp_path)
        host.cut_after = None
    if kind == "damaged":
        (folder / "a.csv").unlink()

    host.requests.clear()
    result = PublicDatasets.download("mango", tmp_path, **{flag: True})
    assert state(tmp_path) == "present" and not (folder / ".download").exists()
    dropped = kind in ("outdated", "cut refresh")
    pruned = dropped and flag == "prune_stale"
    assert result.stale_files == (("old.csv",) if dropped and not pruned else ())
    assert (folder / "old.csv").exists() is (
        kind not in ("absent", "incomplete") and not pruned
    )
    a_from = {"incomplete": "bytes=1000-", "cut refresh": "bytes=1000-"}.get(kind)
    if flag == "force":
        assert host.requests[0] == ("/a.csv", None)
    elif kind in ("outdated", "present"):
        assert host.requests == []
    else:
        assert host.requests == [("/a.csv", a_from)]


@pytest.mark.parametrize("complete", [True, False], ids=["complete", "cut"])
def test_a_folder_of_another_external_dataset_is_foreign(
    tmp_path, host, register, complete
):
    """Renamed by hand: its marker names another dataset, so nothing in it is ours."""
    barley = make_spec(host.add("b.csv", CSV), name="Barley", aliases=())
    register(barley, make_spec(host.add("m.csv", b"mango")))
    host.cut_after = None if complete else 1000
    with contextlib.nullcontext() if complete else pytest.raises(DatasetError):
        PublicDatasets.download("Barley", tmp_path)
    host.cut_after = None
    folder = (tmp_path / "Barley").rename(tmp_path / "Mango_Dry_Matter")
    before = tree(folder)
    assert state(tmp_path) == "foreign"
    for flags in ({}, {"force": True}, {"prune_stale": True}):
        with pytest.raises(DatasetError, match="pass --adopt"):
            PublicDatasets.download("mango", tmp_path, **flags)
    with pytest.raises(DatasetError, match="refusing to delete"):
        PublicDatasets.remove("mango", tmp_path)
    assert tree(folder) == before != {}

    if complete:
        result = PublicDatasets.download("mango", tmp_path, adopt=True)
        assert tree(folder) == {**before, "m.csv": b"mango"}
        assert state(tmp_path) == "present" and result.stale_files == ()
    else:  # the other dataset's staging folder holds what was fetched for it
        with pytest.raises(DatasetError, match=r"\.download is in the way"):
            PublicDatasets.download("mango", tmp_path, adopt=True)
        assert tree(folder) == before


def test_pruning_deletes_nothing_behind_a_link(tmp_path, host, register):
    """A folder that the user has put somewhere else since then, as a link."""
    register(
        make_spec(host.add("a.csv", CSV), host.add("old.csv", b"o", "raw/old.csv"))
    )
    PublicDatasets.download("mango", tmp_path / "data")
    raw = tmp_path / "data" / "Mango_Dry_Matter" / "raw"
    raw.rename(tmp_path / "elsewhere")
    make_directory_link(raw, tmp_path / "elsewhere")
    register(make_spec(host.add("a.csv", CSV + b"new")))
    where = ("--data-dir", str(tmp_path / "data"))
    pruned = run_cli("download", "mango", *where, "--prune-stale", "--json")
    (row,) = json.loads(pruned.stdout)["external_datasets"]
    assert row["stale_files"] == ["raw/old.csv"]
    assert "(kept: behind a link): raw/old.csv" in pruned.stderr
    assert (tmp_path / "elsewhere" / "old.csv").read_bytes() == b"o"


@pytest.mark.skipif(os.name != "nt", reason="needs a file system that ignores case")
def test_pruning_keeps_a_file_whose_name_changed_only_in_case(tmp_path, host, register):
    register(make_spec(host.add("Labels.csv", b"old"), host.add("gone.csv", b"x")))
    PublicDatasets.download("mango", tmp_path)
    register(make_spec(host.add("labels.csv", b"new")))
    PublicDatasets.download("mango", tmp_path, prune_stale=True)
    assert list(tree(tmp_path / "Mango_Dry_Matter").values()) == [b"new"]
    assert state(tmp_path) == "present"


@pytest.mark.parametrize("folder_state", ["outdated", "damaged"])
def test_remove_also_deletes_a_folder_that_is_not_present(
    tmp_path, host, register, folder_state
):
    register(make_spec(host.add("a.csv", CSV), host.add("b.csv", b"b")))
    PublicDatasets.download("mango", tmp_path)
    if folder_state == "outdated":
        register(make_spec(host.add("a.csv", CSV)))
    else:
        (tmp_path / "Mango_Dry_Matter" / "b.csv").unlink()
    assert state(tmp_path) == folder_state
    assert PublicDatasets.remove("mango", tmp_path) > len(CSV)
    assert state(tmp_path) == "absent"


def test_leftovers_of_a_crash_after_the_last_step_are_removed(tmp_path, host, register):
    register(make_spec(host.add("m.csv", CSV)))
    PublicDatasets.download("mango", tmp_path)
    staging = tmp_path / "Mango_Dry_Matter" / ".download"
    staging.mkdir()
    (staging / "000-abc").write_bytes(b"a large archive")
    PublicDatasets.download("mango", tmp_path)
    assert not staging.exists() and len(host.requests) == 1


def test_remove_deletes_only_a_folder_this_dataset_owns(tmp_path, host, register):
    register(make_spec(host.add("m.csv", CSV)))
    folder = tmp_path / "Mango_Dry_Matter"
    folder.mkdir()
    (folder / "mine.csv").write_bytes(b"mine")
    for flags in ({}, {"force": True}, {"prune_stale": True}):
        with pytest.raises(DatasetError, match="pass --adopt"):
            PublicDatasets.download("mango", tmp_path, **flags)
    with pytest.raises(DatasetError, match="refusing to delete"):
        PublicDatasets.remove("mango", tmp_path)
    PublicDatasets.download("mango", tmp_path, adopt=True)
    assert set(tree(folder)) == {"mine.csv", "m.csv"}
    assert PublicDatasets.remove("mango", tmp_path) > len(CSV)
    assert not folder.exists()


def test_a_full_disk_is_reported_before_the_first_request(
    tmp_path, host, register, monkeypatch
):
    """Only what is still to come counts, not what the folder holds already."""
    archive = zip_of({"b.csv": b"b"})
    register(
        make_spec(
            host.add("a.csv", CSV), host.add("b.zip", archive, ".", unpacked_bytes=1)
        )
    )
    usage = SimpleNamespace(free=len(CSV) + len(archive))
    monkeypatch.setattr("shutil.disk_usage", lambda path: usage)
    with pytest.raises(DatasetError, match="needs 6.0 KiB in .*Matter, .*6.0 KiB free"):
        PublicDatasets.download("mango", tmp_path)
    assert host.requests == []
    usage.free += 1
    PublicDatasets.download("mango", tmp_path)
    (tmp_path / "Mango_Dry_Matter" / "b.csv").unlink()
    usage.free = len(archive) + 1
    PublicDatasets.download("mango", tmp_path)
    assert state(tmp_path) == "present"

    # The old file stays until the new one is there, so it makes no room for it.
    register(make_spec(host.add("a.csv", CSV[::-1])))
    usage.free = len(CSV) - 1
    with pytest.raises(DatasetError, match="needs 5.9 KiB"):
        PublicDatasets.download("mango", tmp_path)


def test_a_partial_file_that_is_fetched_again_saves_no_space(
    tmp_path, host, register, monkeypatch
):
    """A hard-linked one starts over, and its bytes stay on the disk."""
    register(make_spec(host.add("m.csv", CSV)))
    host.cut_after = 1000
    with pytest.raises(DatasetError):
        PublicDatasets.download("mango", tmp_path / "data")
    (partial,) = (tmp_path / "data" / "Mango_Dry_Matter" / ".download").iterdir()
    usage = SimpleNamespace(free=len(CSV) - 1000)
    monkeypatch.setattr("shutil.disk_usage", lambda path: usage)
    os.link(partial, tmp_path / "backup")
    with pytest.raises(DatasetError, match="needs 5.9 KiB"):
        PublicDatasets.download("mango", tmp_path / "data")
    (tmp_path / "backup").unlink()
    host.cut_after = None
    PublicDatasets.download("mango", tmp_path / "data")
    assert state(tmp_path / "data") == "present"


def test_progress_counts_the_bytes_of_all_files(tmp_path, host, register):
    register(make_spec(host.add("a.csv", CSV), host.add("b.csv", CSV)))
    recorder = Recorder()
    PublicDatasets.download("mango", tmp_path, progress=recorder)
    for event in recorder.events:
        validate("progress_event", event)
    kinds = [event["event"] for event in recorder.events]
    assert kinds[-3:] == ["progress", "verifying", "done"]
    assert set(kinds[:-2]) == {"progress"}
    last = recorder.events[-3]
    assert last["bytes_done"] == last["bytes_total"] == 2 * len(CSV)
    assert last["pct"] == 100.0


# ----------------------------------------------------------------------------
# Archives
# ----------------------------------------------------------------------------


def zip_of(entries: dict[str, bytes | str]) -> bytes:
    """A zip; a ``str`` value makes a symbolic link to that path."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in entries.items():
            info = zipfile.ZipInfo(name)
            if isinstance(content, str):
                info.create_system = 3
                info.external_attr = (stat.S_IFLNK | 0o777) << 16
            archive.writestr(info, content)
    return buffer.getvalue()


def tar_of(entries: dict[str, bytes | str], link_type: bytes = tarfile.SYMTYPE):
    """A tar.gz; a ``str`` value makes a link of ``link_type`` to that path."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, content in entries.items():
            info = tarfile.TarInfo(name)
            if isinstance(content, str):
                info.type, info.linkname = link_type, content
                archive.addfile(info)
            elif name.endswith("/"):
                info.type = tarfile.DIRTYPE
                archive.addfile(info)
            else:
                info.size = len(content)
                archive.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


@pytest.mark.parametrize("pack", [zip_of, tar_of])
def test_archives_are_unpacked_into_their_folder(tmp_path, host, register, pack):
    top = pack({"./": b"", "./raw/": b"", "./raw/a.hdr": b"ENVI", "raw/a.raw": CSV})
    labels = pack({"labels.csv": b"a,1"})
    register(
        make_spec(
            host.add("cubes", top, "cubes", unpacked_bytes=4 + len(CSV)),
            host.add("labels", labels, ".", unpacked_bytes=3),
            host.add("readme.txt", b"hi"),
        )
    )
    PublicDatasets.download("mango", tmp_path)
    folder = tmp_path / "Mango_Dry_Matter"
    assert tree(folder) == {
        "cubes/raw/a.hdr": b"ENVI",
        "cubes/raw/a.raw": CSV,
        "labels.csv": b"a,1",
        "readme.txt": b"hi",
    }
    assert not (folder / ".download").exists()
    assert state(tmp_path) == "present"


@pytest.mark.parametrize(
    "archive",
    [
        *[
            pytest.param(pack({"good.txt": b"g", name: b"bad"}), id=f"{kind} {name}")
            for kind, pack in (("zip", zip_of), ("tar", tar_of))
            for name in (
                ".",
                "../out.txt",
                "a/../../out.txt",
                "a\\..\\..\\out.txt",
                "/out.txt",
                "C:/out.txt",
                "good.txt:stream",
                MARKER_NAME,
                f"./{MARKER_NAME.upper()}",
                "good.txt.",
                "what?.txt",
                "line\nbreak.txt",
                "folder /file.txt",
                "CON/data.bin",
                "raw/nul",
                "Com1 .tar.gz",
                f"{MARKER_NAME}.tmp",
                ".download/x",
            )
        ],
        pytest.param(zip_of({"good.txt": b"g", "l": "../out"}), id="zip symlink"),
        pytest.param(tar_of({"good.txt": b"g", "l": "../out"}), id="tar symlink"),
        pytest.param(
            tar_of({"good.txt": b"g", "l": "../out"}, tarfile.LNKTYPE),
            id="tar hard link",
        ),
        pytest.param(tar_of({"good.txt": b"g", "l": "x"}, tarfile.FIFOTYPE), id="fifo"),
    ],
)
def test_an_archive_with_an_unsafe_entry_writes_nothing(
    tmp_path, host, register, archive
):
    data_dir = tmp_path / "data"
    register(make_spec(host.add("a.bin", archive, ".", unpacked_bytes=1000)))
    with pytest.raises(DatasetError, match="unsafe entry"):
        PublicDatasets.download("mango", data_dir)
    left = tree(data_dir / "Mango_Dry_Matter")
    assert all(path.startswith(".download/") for path in left), left
    assert state(data_dir) == "incomplete"
    assert {p.name for p in tmp_path.iterdir()} == {"data"}


@pytest.mark.parametrize("pack", [zip_of, tar_of])
def test_an_archive_larger_than_pinned_is_not_unpacked(tmp_path, host, register, pack):
    archive = pack({"a.bin": bytes(600_000), "b.bin": bytes(600_000)})
    register(make_spec(host.add("a.bin", archive, ".", unpacked_bytes=1_000_000)))
    with pytest.raises(DatasetError, match="unpacks to more than 1000000 bytes"):
        PublicDatasets.download("mango", tmp_path)
    left = tree(tmp_path / "Mango_Dry_Matter")
    assert list(left.values()) == [archive]


@pytest.mark.parametrize("pack", [zip_of, tar_of])
@pytest.mark.parametrize("other", ["LABELS.csv", "./labels.csv", "Labels.csv/a.csv"])
def test_two_files_with_one_name_are_refused(tmp_path, host, register, pack, other):
    """On Windows the second one would replace the first without a word, and a file
    and a folder of one name do not go together anywhere."""
    for number, entries in enumerate(
        ({"labels.csv": b"1", other: b"2"}, {other: b"2", "labels.csv": b"1"})
    ):
        register(make_spec(host.add("a.bin", pack(entries), ".", unpacked_bytes=2)))
        with pytest.raises(DatasetError, match="more than one file or folder for"):
            PublicDatasets.download("mango", tmp_path / f"one{number}")

    once = pack({other: b"2"})
    register(
        make_spec(
            host.add("a.bin", once, ".", unpacked_bytes=1),
            host.add("labels.csv", b"1"),
        )
    )
    with pytest.raises(DatasetError, match="more than one file or folder for"):
        PublicDatasets.download("mango", tmp_path / "two")
    left = tree(tmp_path / "two" / "Mango_Dry_Matter")
    assert all(path.startswith(".download/") for path in left)


@pytest.mark.parametrize("order", [("node", "node/b.csv"), ("node/b.csv", "node")])
def test_a_folder_where_a_file_goes_is_found_before_anything_moves(
    tmp_path, host, register, order
):
    folder = tmp_path / "Mango_Dry_Matter"
    old, new = order
    register(make_spec(host.add("a", b"old", "a.csv"), host.add("n", b"n", old)))
    PublicDatasets.download("mango", tmp_path)
    register(make_spec(host.add("a", b"new", "a.csv"), host.add("n", b"m", new)))
    with pytest.raises(DatasetError, match="in the way of n.*move it away"):
        PublicDatasets.download("mango", tmp_path)
    assert (folder / "a.csv").read_bytes() == b"old"
    PublicDatasets.remove("mango", tmp_path)
    PublicDatasets.download("mango", tmp_path)
    assert tree(folder) == {"a.csv": b"new", new: b"m"}


def test_an_interrupted_unpacking_does_not_eat_the_space_for_the_next_one(
    tmp_path, host, register, monkeypatch
):
    archive = zip_of({"a.csv": CSV, "b.csv": CSV})
    register(make_spec(host.add("a.zip", archive, ".", unpacked_bytes=2 * len(CSV))))
    replace_file = os.replace

    def interrupted(source, destination):
        if Path(destination).name == "a.csv":
            raise KeyboardInterrupt
        replace_file(source, destination)

    monkeypatch.setattr(os, "replace", interrupted)
    with pytest.raises(KeyboardInterrupt):
        PublicDatasets.download("mango", tmp_path)
    monkeypatch.setattr(os, "replace", replace_file)
    staging = tmp_path / "Mango_Dry_Matter" / ".download"
    seen = []

    def disk_usage(path):
        seen.append(sum(f.stat().st_size for f in staging.rglob("*") if f.is_file()))
        return SimpleNamespace(free=2 * len(CSV))

    monkeypatch.setattr("shutil.disk_usage", disk_usage)
    PublicDatasets.download("mango", tmp_path)
    assert seen == [len(archive)] and len(host.requests) == 1
    assert state(tmp_path) == "present"


def test_a_broken_archive_leaves_the_present_files_alone(tmp_path, host, register):
    folder = tmp_path / "Mango_Dry_Matter"
    good = zip_of({"a.csv": b"old a", "b.csv": b"old b"})
    register(make_spec(host.add("v1.zip", good, ".", unpacked_bytes=10)))
    PublicDatasets.download("mango", tmp_path)
    broken = bytearray(zip_of({"a.csv": b"new a", "b.csv": b"new b"}))
    broken[broken.rindex(b"b.csv", 0, broken.index(b"PK\x01\x02")) + 6] ^= 0xFF
    register(make_spec(host.add("v2.zip", bytes(broken), ".", unpacked_bytes=10)))
    with pytest.raises(DatasetError, match="failed"):
        PublicDatasets.download("mango", tmp_path)
    assert (folder / "a.csv").read_bytes() == b"old a"
    assert (folder / "b.csv").read_bytes() == b"old b"
    assert state(tmp_path) == "incomplete"


def test_a_file_that_is_no_archive_is_named(tmp_path, host, register):
    register(make_spec(host.add("a.rar", b"Rar!", "cubes", unpacked_bytes=10)))
    with pytest.raises(DatasetError, match="a.rar is neither a zip nor a tar archive"):
        PublicDatasets.download("mango", tmp_path)


def make_directory_link(link: Path, to: Path) -> None:
    """A symbolic link, or a junction where Windows does not allow one."""
    try:
        link.symlink_to(to, target_is_directory=True)
    except OSError:
        import _winapi

        _winapi.CreateJunction(str(to), str(link))


@pytest.mark.parametrize(
    ("as_archive", "link"),
    [(False, "raw"), (True, "raw")],
    ids=["plain file", "archive"],
)
def test_a_link_in_an_adopted_folder_does_not_lead_outside(
    tmp_path, host, register, as_archive, link
):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    folder = tmp_path / "data" / "Mango_Dry_Matter"
    folder.mkdir(parents=True)
    make_directory_link(folder / link, elsewhere)
    (folder / "mine.txt").write_bytes(b"mine")
    if as_archive:
        file = host.add("a.zip", zip_of({"raw/m.csv": CSV}), ".", unpacked_bytes=9999)
    else:
        file = host.add("m.csv", CSV, "raw/m.csv")
    register(make_spec(file))
    with pytest.raises(DatasetError, match="is a link or lies behind one"):
        PublicDatasets.download("mango", tmp_path / "data", adopt=True)
    assert list(elsewhere.iterdir()) == []


def test_a_matching_file_behind_a_link_does_not_become_ours(tmp_path, host, register):
    """Else a later --prune-stale deletes it, outside the dataset folder."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "m.csv").write_bytes(CSV)
    folder = tmp_path / "data" / "Mango_Dry_Matter"
    folder.mkdir(parents=True)
    (folder / "mine.txt").write_bytes(b"mine")
    make_directory_link(folder / "raw", elsewhere)
    register(make_spec(host.add("m.csv", CSV, "raw/m.csv")))
    with pytest.raises(DatasetError, match="is a link or lies behind one"):
        PublicDatasets.download("mango", tmp_path / "data", adopt=True)
    assert (elsewhere / "m.csv").read_bytes() == CSV


def test_a_link_inside_an_adopted_folder_does_not_merge_two_files(
    tmp_path, host, register
):
    folder = tmp_path / "Mango_Dry_Matter"
    (folder / "a").mkdir(parents=True)
    (folder / "mine.txt").write_bytes(b"mine")
    make_directory_link(folder / "b", folder / "a")
    archive = zip_of({"a/x.csv": b"1", "b/x.csv": b"2"})
    register(make_spec(host.add("a.zip", archive, ".", unpacked_bytes=2)))
    with pytest.raises(DatasetError, match="is a link or lies behind one"):
        PublicDatasets.download("mango", tmp_path, adopt=True)
    assert list((folder / "a").iterdir()) == []


@pytest.mark.parametrize("as_archive", [False, True], ids=["plain file", "archive"])
def test_a_hard_link_in_an_adopted_folder_keeps_the_other_file(
    tmp_path, host, register, as_archive
):
    mine = tmp_path / "mine.csv"
    mine.write_bytes(b"mine")
    folder = tmp_path / "data" / "Mango_Dry_Matter"
    folder.mkdir(parents=True)
    os.link(mine, folder / "m.csv")
    if as_archive:
        file = host.add("a.zip", zip_of({"m.csv": CSV}), ".", unpacked_bytes=len(CSV))
    else:
        file = host.add("m.csv", CSV)
    register(make_spec(file))
    PublicDatasets.download("mango", tmp_path / "data", adopt=True)
    assert mine.read_bytes() == b"mine" and (folder / "m.csv").read_bytes() == CSV


@pytest.mark.parametrize("unpacked", [False, True], ids=["download", "unpacked"])
def test_a_link_in_the_staging_folder_is_not_followed(
    tmp_path, host, register, unpacked
):
    mine = tmp_path / "mine.csv"
    mine.write_bytes(b"mine")
    file = host.add("a.zip", zip_of({"m.csv": CSV}), ".", unpacked_bytes=len(CSV))
    register(make_spec(file))
    staging = tmp_path / "data" / "Mango_Dry_Matter" / ".download"
    link = staging / ("unpacked/0" if unpacked else f"000-{file.sha256[:16]}")
    link.parent.mkdir(parents=True)
    try:
        link.symlink_to(mine)
    except OSError:
        pytest.skip("symbolic links need a privilege on this Windows")
    marker = {"state": "downloading", "dataset": "Mango_Dry_Matter"}
    (staging.parent / MARKER_NAME).write_text(json.dumps(marker), encoding="utf-8")
    if unpacked:
        PublicDatasets.download("mango", tmp_path / "data")
    else:
        with pytest.raises(DatasetError, match="is a link or lies behind one"):
            PublicDatasets.download("mango", tmp_path / "data")
    assert mine.read_bytes() == b"mine"


@pytest.mark.parametrize("as_link", [False, True], ids=["folder", "link"])
def test_adopting_does_not_take_over_a_folder_named_like_the_staging_folder(
    tmp_path, host, register, as_link
):
    register(make_spec(host.add("m.csv", CSV)))
    folder = tmp_path / "Mango_Dry_Matter"
    folder.mkdir()
    (folder / "mine.txt").write_bytes(b"mine")
    kept = tmp_path / "elsewhere" if as_link else folder / ".download"
    (kept / "unpacked").mkdir(parents=True)
    (kept / "unpacked" / "mine.csv").write_bytes(b"mine")
    if as_link:
        make_directory_link(folder / ".download", kept)
    with pytest.raises(DatasetError, match=r"\.download is in the way.*Move it away"):
        PublicDatasets.download("mango", tmp_path, adopt=True)
    assert (kept / "unpacked" / "mine.csv").read_bytes() == b"mine"
    assert state(tmp_path) == "foreign" and host.requests == []


def test_a_folder_that_reads_as_absent_may_still_hold_a_staging_folder(
    tmp_path, host, register
):
    register(make_spec(host.add("m.csv", CSV)))
    mine = tmp_path / "Mango_Dry_Matter" / ".download" / "for later"
    mine.mkdir(parents=True)
    assert state(tmp_path) == "absent"
    with pytest.raises(DatasetError, match=r"\.download is in the way.*Move it away"):
        PublicDatasets.download("mango", tmp_path)
    assert mine.exists()


def test_files_in_a_cache_folder_are_the_users(tmp_path, host, register):
    """Only for a Hugging Face dataset a ``.cache`` folder is what the hub left there."""
    register(make_spec(host.add("m.csv", CSV)))
    mine = tmp_path / "Mango_Dry_Matter" / ".cache" / "experiment.npy"
    mine.parent.mkdir(parents=True)
    mine.write_bytes(b"mine")
    assert state(tmp_path) == "foreign"
    with pytest.raises(DatasetError, match="pass --adopt"):
        PublicDatasets.download("mango", tmp_path)


def test_the_marker_is_not_written_through_a_link(tmp_path, host, register):
    mine = tmp_path / "mine.txt"
    mine.write_bytes(b"mine")
    folder = tmp_path / "data" / "Mango_Dry_Matter"
    folder.mkdir(parents=True)
    os.link(mine, folder / f"{MARKER_NAME}.tmp")
    register(make_spec(host.add("m.csv", CSV)))
    PublicDatasets.download("mango", tmp_path / "data", adopt=True)
    assert mine.read_bytes() == b"mine" and state(tmp_path / "data") == "present"


# ----------------------------------------------------------------------------
# License gate
# ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("license", "message"),
    [
        ("CC-BY-NC-4.0", r"licensed CC-BY-NC-4.0 \(https://.*--accept-license"),
        (None, r"No license was found.*with its authors.*--accept-license"),
    ],
)
def test_other_licenses_need_the_users_confirmation(
    tmp_path, host, register, capsys, license, message
):
    url = "https://creativecommons.org/licenses/by-nc/4.0/" if license else None
    spec = make_spec(host.add("m.csv", CSV), license=license, license_url=url)
    register(spec)
    with pytest.raises(DatasetError, match=message):
        PublicDatasets.download("mango", tmp_path)
    assert host.requests == [] and state(tmp_path) == "absent"
    PublicDatasets.download("mango", tmp_path, accept_license=True)
    assert state(tmp_path) == "present"
    assert spec.citation in capsys.readouterr().err


@pytest.mark.parametrize("license", ["CC-BY-NC-4.0", None])
def test_the_confirmation_does_not_stand_for_another_flag(
    tmp_path, host, register, license
):
    url = "https://creativecommons.org/licenses/by-nc/4.0/" if license else None
    register(make_spec(host.add("m.csv", CSV), license=license, license_url=url))
    folder = tmp_path / "Mango_Dry_Matter"
    folder.mkdir()
    (folder / "mine.txt").write_bytes(b"mine")
    with pytest.raises(DatasetError, match="pass --adopt"):
        PublicDatasets.download("mango", tmp_path, accept_license=True)
    with pytest.raises(DatasetError, match="--accept-license"):
        PublicDatasets.download("mango", tmp_path, adopt=True)
    PublicDatasets.download("mango", tmp_path, adopt=True, accept_license=True)
    with pytest.raises(DatasetError, match="--accept-license"):
        PublicDatasets.download("mango", tmp_path, force=True)
    assert len(host.requests) == 1 and state(tmp_path) == "present"


def test_a_link_only_dataset_names_its_page(tmp_path, register):
    register(LINK_ONLY)
    with pytest.raises(DatasetError, match="no direct file link.*data.example.org"):
        PublicDatasets.download("Wheat", tmp_path, accept_license=True)
    assert list(tmp_path.iterdir()) == []


# ----------------------------------------------------------------------------
# CLI: status, download, remove
# ----------------------------------------------------------------------------


def test_cli_keeps_external_rows_under_their_own_key(
    tmp_path, host, register, monkeypatch
):
    """One call may name sets of both kinds; CUVIS.NEXT reads only ``datasets``."""
    lentils = PublicDatasets.get_spec("Lentils")
    data = tmp_path / "data"

    def snapshot(local_dir, **kwargs):
        (Path(local_dir) / "a.cu3s").write_bytes(b"cube")

    hub = SimpleNamespace(list_repo_files=lambda *args, **kwargs: ["a.cu3s"])
    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot)
    monkeypatch.setattr("huggingface_hub.HfApi", lambda: hub)
    barley = make_spec(
        host.add("b.csv", CSV),
        name="Barley",
        aliases=(),
        license="CC-BY-NC-4.0",
        license_url="https://creativecommons.org/licenses/by-nc/4.0/",
    )
    register(barley, LINK_ONLY)
    where = ("--data-dir", str(data))

    refused = run_cli("download", "Barley", *where)
    assert refused.exit_code == 1 and "--accept-license" in refused.stderr

    both = run_cli(
        "download", "lentils", "barley", *where, "--accept-license", "--json"
    )
    assert both.exit_code == 0, both.stderr
    payload = json.loads(both.stdout)
    # The fake host is http; the schema, like the registry, wants https.
    payload["external_datasets"][0]["files"][0]["url"] = "https://x"
    validate("dataset_status", payload)
    (cubert,), (external,) = payload["datasets"], payload["external_datasets"]
    assert cubert["name"] == lentils.name and external["name"] == "Barley"
    for row in (cubert, external):
        assert row["state"] == "present" and row["downloaded"] is True
        assert row["stale_files"] == []

    assert run_cli("status", "barley", "lentils", *where).stdout.index("Lentils ") < (
        run_cli("status", "barley", "lentils", *where).stdout.index("External")
    )
    listed = run_cli("status", *where).stdout
    assert "Wheat" not in listed
    cuberts, heading, others = listed.partition("External datasets")
    assert heading and "Barley" not in cuberts
    assert re.search(r"Barley\s+present", others) and "Lentils" not in others
    default = json.loads(run_cli("status", *where, "--json").stdout)
    assert "external_datasets" not in default and len(default["datasets"]) == 7
    flagged = json.loads(run_cli("status", *where, "--json", "--external").stdout)
    assert flagged["datasets"] == default["datasets"]
    assert [r["name"] for r in flagged["external_datasets"]] == ["Barley"]
    named = json.loads(run_cli("status", "Barley", *where, "--json").stdout)
    assert named["datasets"] == [] and len(named["external_datasets"]) == 1

    removed = run_cli("remove", "Barley", *where, "--json")
    assert removed.exit_code == 0 and not (data / "Barley").exists()
    (row,) = json.loads(removed.stdout)["removed"]
    assert row["name"] == "Barley" and row["freed_bytes"] > len(CSV)
