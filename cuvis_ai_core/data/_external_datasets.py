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
from pathlib import Path, PurePosixPath
from typing import IO, Any, NamedTuple, cast
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from cuvis_ai_core import __version__
from cuvis_ai_core.data._provisioning import (
    MARKER_NAME,
    ProgressEmitter,
    format_bytes,
    sha256_of,
)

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
    dois: tuple[str, ...] = ()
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

_UNPACKED = "unpacked"
"""Folder in the staging folder for the contents of archives."""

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

    Everything happens in ``<target>/.download`` first: the files arrive there, where a
    later call continues what an interrupted one left, their size and sha256 are
    checked, and archives are unpacked. Only when all of that went well the files move
    into place, so a failure before that leaves the present ones alone. The staging
    folder stays until the caller has recorded the result: :func:`clear_staging`.
    """
    staging = _inside(target, STAGING_DIR)
    if force:
        clear_staging(target)
    # Left by an interrupted run and quick to make again from the archives beside it.
    shutil.rmtree(staging / _UNPACKED, ignore_errors=True)
    in_place = {f for f in spec.files if not force and _is_in_place(f, target)}
    missing = {
        _inside(target, f"{STAGING_DIR}/{number:03d}-{file.sha256[:16]}"): file
        for number, file in enumerate(spec.files)
        if file not in in_place
    }
    _require_disk_space(missing, target)
    staging.mkdir(exist_ok=True)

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

    ready = _Ready(target, in_place)
    for staged, file in missing.items():
        if file.unpacked_bytes is None:
            ready.add(file.path, staged)
    for staged, file in missing.items():
        if file.unpacked_bytes is not None:
            _unpack(staged, file, ready)
    return ready.move_into_place()


class _Ready:
    """Checked files in the staging folder and where each of them goes."""

    def __init__(self, target: Path, in_place: Iterable[ExternalFile]) -> None:
        self._target = target
        self._staged: dict[str, Path] = {}
        self._files: set[str] = set()
        self._folders: set[str] = set()
        self._in_place = [file.path for file in in_place]
        for path in self._in_place:
            self._take(path)
        self._unpacked = target / STAGING_DIR / _UNPACKED
        self._unpacked.mkdir()

    def _take(self, path: str) -> None:
        """Refuse a name that is taken already. Windows ignores case, so we do too."""
        name = PurePosixPath(path.casefold())
        folders = {folder.as_posix() for folder in name.parents}
        taken = name.as_posix() in self._files or name.as_posix() in self._folders
        if taken or folders & self._files:
            raise ValueError(f"the dataset has more than one file or folder for {path}")
        self._files.add(name.as_posix())
        self._folders |= folders

    def add(self, path: str, staged: Path | None = None) -> Path:
        """``staged`` becomes ``path`` in the dataset folder.

        Without ``staged`` this returns a new place in the staging folder to write to.
        """
        self._take(path)
        destination = _inside(self._target, path)
        in_the_way = [p for p in destination.parents if p.is_file()]
        if destination.is_dir():
            in_the_way.append(destination)
        if in_the_way:
            raise ValueError(f"{in_the_way[0]} is in the way of {path}; move it away")
        self._staged[path] = staged or self._unpacked / str(len(self._staged))
        return self._staged[path]

    def move_into_place(self) -> list[str]:
        """Move everything; returns all paths, also of the files that were there."""
        for path, staged in self._staged.items():
            destination = self._target / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged, destination)
        return sorted([*self._in_place, *self._staged])


def _require_disk_space(missing: dict[Path, ExternalFile], target: Path) -> None:
    """Stop before a download that cannot fit; an archive and its contents both count."""
    needed = sum(f.size_bytes + (f.unpacked_bytes or 0) for f in missing.values())
    needed -= sum(_arrived_bytes(file, staged) for staged, file in missing.items())
    free = shutil.disk_usage(target).free
    if needed > free:
        raise OSError(
            f"it needs {format_bytes(needed)} in {target}, which has "
            f"{format_bytes(free)} free"
        )


def clear_staging(target: Path) -> None:
    """Delete the staging folder of a dataset folder."""
    shutil.rmtree(target / STAGING_DIR, ignore_errors=True)


def _is_in_place(file: ExternalFile, target: Path) -> bool:
    """A plain file already there with the pinned bytes (an archive is gone once unpacked)."""
    if file.unpacked_bytes is not None:
        return False
    path = _inside(target, file.path)
    return (
        path.is_file()
        and path.stat().st_size == file.size_bytes
        and sha256_of(path) == file.sha256
    )


def _arrived_bytes(file: ExternalFile, staged: Path) -> int:
    """How much of ``file`` the staging folder holds for the download to build on."""
    if not staged.is_file():
        return 0
    found = staged.stat()
    if found.st_nlink > 1 and found.st_size != file.size_bytes:
        return 0  # a backup tool's hard link: writing on would change its copy
    return found.st_size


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
        fp.close()  # urllib would read the page that came with it, whatever its size
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(file: ExternalFile, offset: int) -> tuple[Any, int]:
    """Request ``file`` from ``offset`` on; returns the response and where it really starts.

    A host that ignores the range, refuses it or answers another one starts at 0.
    """
    headers = {"User-Agent": f"cuvis-ai-core/{__version__}"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = Request(file.url, headers=headers)
    try:
        response = build_opener(_NoDowngrade).open(request, timeout=_TIMEOUT_SECONDS)
    except HTTPError as exc:
        exc.close()
        if exc.code == 416 and offset:
            return _open(file, 0)
        raise
    if response.status != 206 or not offset:
        return response, 0
    the_rest = f"bytes {offset}-{file.size_bytes - 1}/"
    if response.headers.get("Content-Range", "").startswith(the_rest):
        return response, offset
    response.close()
    return _open(file, 0)


def _fetch(
    file: ExternalFile, staged: Path, report: Callable[[int], None], bytes_before: int
) -> None:
    """Download ``file`` to ``staged``, continuing what is there already.

    ``bytes_before`` counts the files before this one, for the progress.
    """
    size = _arrived_bytes(file, staged)
    if size == file.size_bytes:
        report(bytes_before + size)
        return
    response, size = _open(file, size)
    with response:
        length = response.headers.get("Content-Length")
        if length is not None and size + int(length) != file.size_bytes:
            # Another file or an error page: refused before it replaces anything.
            raise _wrong_size(file, size + int(length))
        if not size:
            staged.unlink(missing_ok=True)
        with staged.open("ab") as out:
            # read1 returns what is there; read has no limit for a negative chunk length.
            while size <= file.size_bytes and (chunk := response.read1(_CHUNK)):
                out.write(chunk)
                size += len(chunk)
                report(bytes_before + min(size, file.size_bytes))
            _sync(out)
    if size > file.size_bytes or (size < file.size_bytes and length is None):
        staged.unlink()
        raise _wrong_size(file, size)
    if size < file.size_bytes:
        # urllib reports a dropped connection like a normal end of the body.
        raise OSError(
            f"the connection to {urlsplit(file.url).netloc} ended after {size} of "
            f"{file.size_bytes} bytes; run the command again to continue"
        )


def _sync(out: IO[bytes]) -> None:
    """Bring a written file to the disk, before the marker that says it is complete."""
    out.flush()
    os.fsync(out.fileno())


def _wrong_size(file: ExternalFile, size: int) -> ValueError:
    """The error for an answer that cannot be the pinned file."""
    return ValueError(
        f"{file.url} sends {size} bytes instead of the pinned {file.size_bytes}"
    )


# ---------------------------------------------------------------------------
# Unpacking
# ---------------------------------------------------------------------------


def _inside(target: Path, relative: str) -> Path:
    """``target / relative``, refused when a link stands there or on the way."""
    destination = target / relative
    if destination.resolve() != target.resolve() / relative:
        raise ValueError(f"{destination} is a link or lies behind one")
    return destination


def _unpack(staged: Path, file: ExternalFile, ready: _Ready) -> None:
    """Unpack a zip or tar into the staging folder and hand its files to ``ready``.

    The contents come from somebody else: every entry is checked before the first byte
    is written.
    """
    # tar first: a zip as the last member of a plain tar looks like a zip from its end.
    if tarfile.is_tarfile(staged):
        with tarfile.open(staged) as tar:
            _unpack_entries(
                (
                    _Entry(m.name, m.isdir(), m.isreg(), m.size, tar.extractfile, m)
                    for m in tar
                ),
                file,
                ready,
            )
    elif zipfile.is_zipfile(staged):
        with zipfile.ZipFile(staged) as archive:
            _unpack_entries(
                (
                    _Entry(
                        m.filename,
                        m.is_dir(),
                        not stat.S_ISLNK(m.external_attr >> 16),
                        m.file_size,
                        archive.open,
                        m,
                    )
                    for m in archive.infolist()
                ),
                file,
                ready,
            )
    else:
        raise ValueError(f"{file.url} is neither a zip nor a tar archive")


class _Entry(NamedTuple):
    """One entry of a zip or tar, read through ``open_member(member)``."""

    name: str
    is_dir: bool
    is_regular: bool
    size: int
    open_member: Callable[[Any], IO[bytes] | None]
    member: Any


_NOT_ON_WINDOWS = frozenset('\\:*?"<>|') | {chr(code) for code in range(32)}
"""Characters no file name has on Windows."""

_WINDOWS_DEVICES = frozenset(
    ["con", "prn", "aux", "nul", "conin$", "conout$"]
    + [f"{port}{number}" for port in ("com", "lpt") for number in "123456789¹²³"]
)
"""Names Windows keeps for devices, whatever extension follows."""


def _unpack_entries(
    entries: Iterable[_Entry], file: ExternalFile, ready: _Ready
) -> None:
    """Check every entry, then write the regular files into the staging folder."""
    to_write: list[tuple[_Entry, Path]] = []
    unpacked_bytes = 0
    for entry in entries:
        parts = [part for part in entry.name.split("/") if part not in ("", ".")]
        path = PurePosixPath(file.path, *parts)
        first = path.parts[0].casefold() if path.parts else ""
        if (
            not (entry.is_dir or (entry.is_regular and parts))
            or entry.name.startswith("/")
            or set(entry.name) & _NOT_ON_WINDOWS
            # "..", and names that Windows changes: it drops trailing dots and spaces.
            or any(part[-1] in ". " for part in parts)
            or any(
                part.split(".")[0].rstrip().casefold() in _WINDOWS_DEVICES
                for part in parts
            )
            or first.startswith(MARKER_NAME)
            or first == STAGING_DIR
        ):
            raise ValueError(f"unsafe entry {entry.name!r} in {file.url}")
        if entry.is_dir:
            continue
        # Checked while listing: reading on through a tar means unpacking this entry.
        unpacked_bytes += entry.size
        if unpacked_bytes > (file.unpacked_bytes or 0):
            raise ValueError(
                f"{file.url} unpacks to more than {file.unpacked_bytes} bytes"
            )
        to_write.append((entry, ready.add(path.as_posix())))

    for entry, unpacked in to_write:
        source = cast(IO[bytes], entry.open_member(entry.member))
        with source, unpacked.open("xb") as out:
            shutil.copyfileobj(source, out, _CHUNK)
            _sync(out)
