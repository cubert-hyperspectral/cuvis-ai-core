"""Preserve child-runtime logs before their session tree is deleted.

A child that exits abnormally leaves its only postmortem evidence in
``child.stdout.log`` / ``child.stderr.log`` under the session scratch
tree — and every teardown path ends in ``rmtree`` of that tree. This
module copies those logs aside first, into ``.crash_logs/`` under the
composer cache root (dot-prefixed, never a cache entry), so a crash can
still be diagnosed after cleanup.

Preservation is idempotent per child (session id plus endpoint): the failing
RPC preserves the logs at the moment of death so the client learns where they
are, and the later retire or ``close_session`` teardown asks again and is
handed the same directory instead of copying a second one. A later child of
the same session (dead-child recovery, a pipeline switch) gets its own copy.

The cache root comes from the stdlib-only ``cache_paths`` leaf, so importing
this module never pays the composer's (and its transitive) import cost.
"""

from __future__ import annotations

import os
import shutil
import threading
import time
from collections.abc import Iterable
from pathlib import Path

from loguru import logger

from cuvis_ai_core.orchestrator.cache_paths import resolve_cache_root
from cuvis_ai_core.orchestrator.spawner import format_exit_code

# Operator override for where preserved logs land. When unset they live
# under the composer's cache root so an operator finds them next to the
# composed envs the crashed child ran from.
_CRASH_DIR_ENV = "CUVIS_RUNTIME_CRASH_DIR"
CRASH_LOGS_DIRNAME = ".crash_logs"

_MARKER_NAME = "crash_info.txt"
_MAX_CRASH_DIRS = 5
# Folders one session may get within one second before the store gives up.
_MAX_SAME_SECOND_DIRS = 100

# One preserved directory per crashed child, keyed by session id and the
# child's endpoint. Two callers race for a crashed child (the failing RPC
# and the later retire or close_session teardown, plus the orphan reaper),
# and each would otherwise create its own timestamped copy. The lock is held
# across the copy so the loser of the race waits and then sees the winner's
# directory. Only successful preservations are recorded, so a failed attempt
# can still be retried. The endpoint is part of the key because a session
# runs several children over its life (dead-child recovery, a pipeline
# switch): the second crash in one session must get its own copy, not the
# first crash's directory. One Path per crashed child lives here for the
# life of the process.
_preserve_lock = threading.Lock()
_preserved: dict[tuple[str, str | None], Path] = {}


def reset_for_tests() -> None:
    """Forget which sessions have preserved logs (test isolation only)."""
    with _preserve_lock:
        _preserved.clear()


def crash_dir_root() -> Path:
    """Resolve where preserved child logs are stored.

    ``$CUVIS_RUNTIME_CRASH_DIR`` when set, else
    ``<composer cache root>/.crash_logs``.
    """
    override = os.environ.get(_CRASH_DIR_ENV)
    if override:
        return Path(override)
    return resolve_cache_root(None) / CRASH_LOGS_DIRNAME


def preserve_child_logs(
    log_paths: Iterable[Path | None],
    *,
    session_id: str,
    exit_code: int | None = None,
    endpoint: str | None = None,
) -> Path | None:
    """Copy a dead child's log files into the crash-log store.

    Returns the destination directory, or ``None`` when nothing could be
    preserved. Idempotent per child (``session_id`` plus ``endpoint``): a
    repeat call for a child whose logs are already preserved returns the
    recorded directory without copying anything a second time, while the
    next child of the same session gets its own copy. Best-effort by design:
    session teardown must never fail because a log file is missing, still
    locked (Windows), or the store is unwritable.
    """
    key = (session_id, endpoint)
    with _preserve_lock:
        recorded = _preserved.get(key)
        if recorded is not None:
            return recorded
        destination = _copy_child_logs(
            log_paths, session_id=session_id, exit_code=exit_code, endpoint=endpoint
        )
        if destination is not None:
            _preserved[key] = destination
        return destination


def _copy_child_logs(
    log_paths: Iterable[Path | None],
    *,
    session_id: str,
    exit_code: int | None,
    endpoint: str | None,
) -> Path | None:
    """Do the actual copy for :func:`preserve_child_logs` (called under the lock)."""
    try:
        # Only real path-likes: a caller reading log paths off a child handle
        # with getattr can hand us anything, and a stray object must not turn
        # into a half-populated crash directory.
        candidates = [Path(p) for p in log_paths if isinstance(p, (str, Path))]
        files = [p for p in candidates if p.exists()]
        if not files:
            return None
        destination = _new_crash_dir(
            crash_dir_root(), time.strftime("%Y%m%d-%H%M%S"), session_id
        )
        # Content and timestamps are copied in two steps (copy2 may do both in one native
        # call that fails halfway): a complete content copy counts, failed timestamps
        # do not matter, and a copy cut off midway is kept as the only evidence left.
        complete = 0
        partial = 0
        for log_file in files:
            target = destination / log_file.name
            try:
                shutil.copyfile(log_file, target)
            except OSError as exc:
                logger.warning(f"Could not preserve {log_file}: {exc}")
                if _has_content(target):
                    partial += 1
                continue
            complete += 1
            try:
                shutil.copystat(log_file, target)
            except OSError:
                pass
        if not complete and not partial:
            # Nothing to keep, and the next attempt gets a folder of its own: an empty one
            # left here would count against the store and push real crashes out.
            shutil.rmtree(destination, ignore_errors=True)
            return None
        code_text = format_exit_code(exit_code) if exit_code is not None else "unknown"
        marker = (
            f"session_id: {session_id}\n"
            f"exit_code: {code_text}\n"
            f"endpoint: {endpoint or 'unknown'}\n"
            f"preserved_at: {time.strftime('%Y-%m-%dT%H:%M:%S')}\n"
            f"copy: {'complete' if complete == len(files) else 'incomplete'}"
            f" ({complete} of {len(files)} files whole)\n"
        )
        try:
            (destination / _MARKER_NAME).write_text(marker, encoding="utf-8")
        except OSError as exc:
            # The logs are kept and recorded either way; an unrecorded folder would be
            # copied again by every later attempt.
            logger.warning(f"Could not write {_MARKER_NAME} in {destination}: {exc}")
        _prune_crash_dirs(destination.parent)
        return destination
    except Exception as exc:
        logger.warning(f"Could not preserve child logs for {session_id}: {exc}")
        return None


def _has_content(copy: Path) -> bool:
    """Whether a failed copy left a file with at least one byte in it."""
    try:
        return copy.is_file() and copy.stat().st_size > 0
    except OSError:
        return False


def _new_crash_dir(root: Path, stamp: str, session_id: str) -> Path:
    """Create ``<stamp>-<session_id>``, or ``<stamp>-<n>-<session_id>`` when that exists.

    The name is precise to the second, and two children of one session can die in the
    same second; each gets a folder of its own instead of overwriting the other's logs.
    Raises ``FileExistsError`` once ``_MAX_SAME_SECOND_DIRS`` names are taken.
    """
    root.mkdir(parents=True, exist_ok=True)
    name = f"{stamp}-{session_id}"
    for attempt in range(2, _MAX_SAME_SECOND_DIRS + 2):
        destination = root / name
        try:
            destination.mkdir()
            return destination
        except FileExistsError:
            name = f"{stamp}-{attempt}-{session_id}"
    raise FileExistsError(f"{_MAX_SAME_SECOND_DIRS} crash folders of {stamp} taken")


def _prune_crash_dirs(root: Path) -> None:
    """Bound the crash-log store to the newest ``_MAX_CRASH_DIRS`` entries."""
    try:
        entries = sorted(
            (p for p in root.iterdir() if p.is_dir()),
            key=lambda p: p.stat().st_mtime,
        )
    except OSError:
        return
    for stale in entries[:-_MAX_CRASH_DIRS]:
        shutil.rmtree(stale, ignore_errors=True)


# The spawner writes the child's streams as ``child.stdout.log`` /
# ``child.stderr.log`` under the session scratch tree. The orphan reaper
# knows only that tree (from the lease), not the individual log paths.
_LOG_GLOB = "child.*.log"


def preserve_session_logs(session_root: Path, *, session_id: str) -> Path | None:
    """Preserve every child log found under a session's scratch tree.

    The orphan reaper's counterpart to :func:`preserve_child_logs`: it
    works from a lease, which records the session root but not the log
    paths, nor an exit code (the parent that spawned the child is gone,
    so the marker records ``unknown``). Best-effort like its sibling;
    returns the destination, or ``None`` when nothing was preserved.
    """
    try:
        log_files = sorted(session_root.rglob(_LOG_GLOB))
    except OSError as exc:
        logger.warning(f"Could not scan {session_root} for child logs: {exc}")
        return None
    if not log_files:
        return None
    return preserve_child_logs(log_files, session_id=session_id)
