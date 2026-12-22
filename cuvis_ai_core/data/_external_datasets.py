"""External datasets: public sets that others publish, downloaded from their own host.

:class:`~cuvis_ai_core.data.public_datasets.PublicDatasets` is the interface; this
module holds what is particular to these sets: the row type with its credit and
license, the table and the download.

Rules for a row in :data:`EXTERNAL_DATASETS`:

* ``license`` is the license of the data, not of the paper about it. ``None`` means
  that none was found. Only a license in :data:`COMMERCIAL_LICENSES` downloads
  without the user's confirmation.
* Every file is pinned by size and sha256, taken from a download that somebody looked
  into. The host may change or replace a file; the pin decides what is accepted.
* A set without a direct file link has no ``files`` and is listed as link only.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tarfile
import time
import zipfile
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path, PurePosixPath
from typing import IO, Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from cuvis_ai_core import __version__
from cuvis_ai_core.data._provisioning import MARKER_NAME, ProgressEmitter, sha256_of

COMMERCIAL_LICENSES: frozenset[str] = frozenset(
    {"Apache-2.0", "CC-BY-4.0", "CC0-1.0", "MIT"}
)
"""SPDX ids of data licenses that allow commercial use."""


@dataclass(frozen=True, slots=True)
class ExternalFile:
    """One file of an external dataset at its origin."""

    url: str
    path: str
    """Where it lands in the dataset folder; for an archive the folder it unpacks into."""
    size_bytes: int
    sha256: str
    unpacked_bytes: int | None = None
    """Set for an archive (zip, tar): it is unpacked, and never to more than this."""


@dataclass(frozen=True, slots=True)
class ExternalDatasetSpec:
    """One external dataset: whom to credit, what its license allows, what to download."""

    name: str
    display_name: str
    summary: str
    description: str
    tags: tuple[str, ...]
    title: str
    authors: tuple[str, ...]
    citation: str
    landing_page: str
    version: str
    license: str | None
    license_url: str | None = None
    doi: str | None = None
    files: tuple[ExternalFile, ...] = ()
    aliases: tuple[str, ...] = ()

    @property
    def target_dir(self) -> str:
        """The folder under the datasets folder."""
        return self.name

    @property
    def size_bytes(self) -> int:
        """Bytes to download."""
        return sum(f.size_bytes for f in self.files)

    @property
    def revision(self) -> str:
        """Hash over the pinned contents, so a changed pin makes a folder ``outdated``."""
        pins = [[f.path, f.sha256, f.unpacked_bytes is not None] for f in self.files]
        return hashlib.sha256(json.dumps(pins).encode()).hexdigest()[:40]

    @property
    def link_only(self) -> bool:
        """No direct file link: the user gets the data from the landing page."""
        return not self.files

    @property
    def commercial_use(self) -> bool:
        """Whether the license of the data is known to allow commercial use."""
        return self.license in COMMERCIAL_LICENSES

    @property
    def source(self) -> str:
        """The host, for messages."""
        return urlsplit(self.landing_page).netloc

    def marker_fields(self) -> dict[str, Any]:
        """What the on-disk marker says about where the files come from."""
        return {
            "dataset": self.name,
            "origin": self.landing_page,
            "license": self.license,
            "citation": self.citation,
        }

    def owns(self, marker: dict[str, Any]) -> bool:
        """Whether ``marker`` was written for this dataset."""
        return marker.get("dataset") == self.name

    def to_json_dict(self) -> dict[str, Any]:
        """The ``EXTSPEC`` object of the ``--json`` contract (``dataset_list.schema.json``)."""
        return {
            **asdict(self),
            "target_dir": self.target_dir,
            "revision": self.revision,
            "size_bytes": self.size_bytes,
            "link_only": self.link_only,
            "commercial_use": self.commercial_use,
        }


EXTERNAL_DATASETS: tuple[ExternalDatasetSpec, ...] = ()
"""The external datasets, in display order."""


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

STAGING_DIR = ".download"
"""Folder inside the dataset folder that holds files until all are checked."""

_CHUNK = 1 << 20  # 1 MiB
_TIMEOUT_SECONDS = 60.0
_PROGRESS_SECONDS = 0.5


def fetch_files(
    spec: ExternalDatasetSpec,
    target: Path,
    *,
    force: bool = False,
    progress: ProgressEmitter | None = None,
) -> list[str]:
    """Bring every pinned file of ``spec`` into ``target``; returns the paths in there.

    Files arrive in ``<target>/.download`` first, where a later call continues what an
    interrupted one left. Only when size and sha256 of all of them are right, they are
    moved into place and archives are unpacked. The staging folder stays until the
    caller has recorded the result: :func:`clear_staging`.
    """
    staging = _inside(target, STAGING_DIR)
    if force:
        clear_staging(target)
    staging.mkdir(exist_ok=True)

    in_place = [f for f in spec.files if not force and _is_in_place(f, target)]
    missing = {
        staging / f"{number:03d}-{file.sha256[:16]}": file
        for number, file in enumerate(spec.files)
        if file not in in_place
    }
    bytes_done = sum(f.size_bytes for f in in_place)
    report = _progress_reporter(progress, spec)
    for staged, file in missing.items():
        _fetch(file, staged, report, bytes_done)
        bytes_done += file.size_bytes

    if progress is not None:
        progress.verifying(spec.name)
    for staged, file in missing.items():
        if sha256_of(staged) != file.sha256:
            staged.unlink()
            raise ValueError(
                f"sha256 mismatch for {file.path}: {file.url} no longer serves the "
                "pinned file"
            )

    paths = [f.path for f in in_place]
    for staged, file in missing.items():
        if file.unpacked_bytes is not None:
            paths += _unpack(staged, file, target)
        else:
            destination = _inside(target, file.path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged, destination)
            paths.append(file.path)
    return sorted(set(paths))


def clear_staging(target: Path) -> None:
    """Delete the staging folder of a dataset folder."""
    shutil.rmtree(target / STAGING_DIR, ignore_errors=True)


def _is_in_place(file: ExternalFile, target: Path) -> bool:
    """A plain file already there with the pinned bytes (an archive is gone once unpacked)."""
    path = target / file.path
    return (
        file.unpacked_bytes is None
        and path.is_file()
        and path.stat().st_size == file.size_bytes
        and sha256_of(path) == file.sha256
    )


def _progress_reporter(
    progress: ProgressEmitter | None, spec: ExternalDatasetSpec
) -> Callable[[int], None]:
    """A callback for the bytes landed so far that emits at most twice a second."""
    total = spec.size_bytes
    last = 0.0

    def report(bytes_done: int) -> None:
        nonlocal last
        now = time.monotonic()
        if progress is None or (bytes_done < total and now - last < _PROGRESS_SECONDS):
            return
        last = now
        percent = round(100.0 * bytes_done / total, 1)
        progress.progress(spec.name, bytes_done, total, percent)

    return report


class _NoDowngrade(HTTPRedirectHandler):
    """Follows redirects to storage hosts, but never from https to http."""

    def redirect_request(
        self, req: Request, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> Request | None:
        if req.type == "https" and urlsplit(newurl).scheme != "https":
            raise URLError(f"{req.full_url} redirects from https to http")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(url: str, offset: int) -> tuple[Any, int]:
    """Request ``url`` from ``offset`` on; returns the response and where it really starts.

    A host that ignores the range, refuses it or answers another one starts at 0.
    """
    headers = {"User-Agent": f"cuvis-ai-core/{__version__}"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = Request(url, headers=headers)
    try:
        response = build_opener(_NoDowngrade).open(request, timeout=_TIMEOUT_SECONDS)
    except HTTPError as exc:
        exc.close()
        if exc.code == 416 and offset:
            return _open(url, 0)
        raise
    if response.status != 206 or not offset:
        return response, 0
    if response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
        return response, offset
    response.close()
    return _open(url, 0)


def _fetch(
    file: ExternalFile, staged: Path, report: Callable[[int], None], bytes_before: int
) -> None:
    """Download ``file`` to ``staged``, continuing what is there already.

    ``bytes_before`` counts the files before this one, for the progress.
    """
    size = staged.stat().st_size if staged.is_file() else 0
    if size == file.size_bytes:
        report(bytes_before + size)
        return
    response, size = _open(file.url, size)
    with response, staged.open("ab" if size else "wb") as out:
        while size <= file.size_bytes and (chunk := response.read(_CHUNK)):
            out.write(chunk)
            size += len(chunk)
            report(bytes_before + min(size, file.size_bytes))
    if size > file.size_bytes:
        staged.unlink()
        raise ValueError(
            f"{file.url} sends more than the pinned {file.size_bytes} bytes"
        )
    if size < file.size_bytes:
        # urllib reports a dropped connection like a normal end of the body.
        raise OSError(
            f"the connection to {urlsplit(file.url).netloc} ended after {size} of "
            f"{file.size_bytes} bytes; run the command again to continue"
        )


# ---------------------------------------------------------------------------
# Unpacking
# ---------------------------------------------------------------------------


def _inside(target: Path, relative: str) -> Path:
    """``target / relative``, refused when a link on the way leads out of ``target``."""
    destination = target / relative
    if not destination.resolve().is_relative_to(target.resolve()):
        raise ValueError(f"{relative} leads out of the dataset folder {target}")
    return destination


def _unpack(staged: Path, file: ExternalFile, target: Path) -> list[str]:
    """Unpack a zip or tar into ``target / file.path``; returns the paths in ``target``.

    The contents come from somebody else: every entry is checked before the first byte
    is written, and writing stops at ``file.unpacked_bytes``.
    """
    entries: list[_Entry]
    # tar first: a zip as the last member of a plain tar looks like a zip from its end.
    if tarfile.is_tarfile(staged):
        with tarfile.open(staged) as tar:
            entries = [
                (m.name, m.isdir(), m.isreg(), partial(tar.extractfile, m)) for m in tar
            ]
            return _write_entries(entries, file, target)
    if zipfile.is_zipfile(staged):
        with zipfile.ZipFile(staged) as archive:
            entries = [
                (
                    m.filename,
                    m.is_dir(),
                    not stat.S_ISLNK(m.external_attr >> 16),
                    partial(archive.open, m),
                )
                for m in archive.infolist()
            ]
            return _write_entries(entries, file, target)
    raise ValueError(f"{file.url} is neither a zip nor a tar archive")


_Entry = tuple[str, bool, bool, Callable[[], IO[bytes] | None]]
"""Name, whether it is a folder, whether it is a regular file, how to open it."""


def _write_entries(
    entries: Iterable[_Entry], file: ExternalFile, target: Path
) -> list[str]:
    """Write the regular files of an archive, once every entry passed the check."""
    to_write = []
    for name, is_dir, is_regular, open_entry in entries:
        parts = [part for part in name.split("/") if part not in ("", ".")]
        relative = PurePosixPath(file.path, *parts)
        # Windows ignores case, trailing dots and trailing spaces in a file name.
        first = relative.parts[0].rstrip(". ").casefold() if relative.parts else ""
        if (
            not (is_dir or is_regular)
            or name.startswith("/")
            or ".." in parts
            or set(name) & {"\\", ":"}
            or first in (MARKER_NAME, STAGING_DIR)
        ):
            raise ValueError(f"unsafe entry {name!r} in {file.url}")
        if not is_dir:
            destination = _inside(target, relative.as_posix())
            to_write.append((relative.as_posix(), destination, open_entry))

    left = file.unpacked_bytes or 0
    for _, destination, open_entry in to_write:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with open_entry() as source, destination.open("wb") as out:  # type: ignore[union-attr]
            while chunk := source.read(_CHUNK):
                left -= len(chunk)
                if left < 0:
                    raise ValueError(
                        f"{file.url} unpacks to more than {file.unpacked_bytes} bytes"
                    )
                out.write(chunk)
    return [relative for relative, _, _ in to_write]
