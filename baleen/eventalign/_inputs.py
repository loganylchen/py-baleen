"""Input-file index staging.

Random access into the signal (BLOW5) and reference (FASTA) files needs an
index file next to them (``<blow5>.idx``, ``<fasta>.fai``).  The libraries
create one on first use, which fails when the input lives in a read-only
location and races when several worker processes open the same file at
once.  The helpers here build each index exactly once, in the parent
process, before workers start.  When the input's directory is not
writable, the input is symlinked into a staging directory and indexed
there; the returned path is the one workers should open.

Public API
----------
- ``ensure_blow5_index(blow5, stage_dir)``
- ``ensure_fasta_index(fasta, stage_dir)``
"""

from __future__ import annotations

import hashlib
import importlib
import logging
import os
from pathlib import Path
from typing import Callable, Sequence, Union

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]


def _build_blow5_index(path: Path) -> None:
    pyslow5 = importlib.import_module("pyslow5")
    handle = pyslow5.Open(str(path), "r")
    try:
        handle.get_read_ids()  # builds <path>.idx when it is missing
    finally:
        handle.close()


def _build_fasta_index(path: Path) -> None:
    pysam = importlib.import_module("pysam")
    pysam.faidx(str(path))


def _index_is_fresh(index: Path, source: Path) -> bool:
    try:
        return index.stat().st_mtime_ns >= source.stat().st_mtime_ns
    except OSError:
        return False


def _indexes_current(base: Path, source: Path, suffixes: Sequence[str]) -> bool:
    return all(
        Path(f"{base}{sfx}").exists() and _index_is_fresh(Path(f"{base}{sfx}"), source)
        for sfx in suffixes
    )


def _remove_indexes(base: Path, suffixes: Sequence[str]) -> None:
    for sfx in suffixes:
        Path(f"{base}{sfx}").unlink(missing_ok=True)


def _ensure_index(
    path: PathLike,
    stage_dir: PathLike,
    index_suffixes: Sequence[str],
    build: Callable[[Path], None],
) -> Path:
    """Return a path to ``path`` (or a staged symlink to it) with current indexes.

    Every file in ``index_suffixes`` must exist and be at least as new as
    the source; otherwise all of them are rebuilt together — in place when
    the directory is writable, else on a staged symlink.
    """
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Input file not found: {source}")
    if _indexes_current(source, source, index_suffixes):
        return source
    if os.access(source.parent, os.W_OK):
        logger.info("Indexing %s", source)
        _remove_indexes(source, index_suffixes)
        build(source)
        return source

    # Read-only location: index a symlink inside the staging directory.  The
    # name carries a hash of the resolved path so that two inputs with the
    # same file name do not collide.
    resolved = source.resolve()
    digest = hashlib.sha1(str(resolved).encode("utf-8")).hexdigest()[:8]
    stage = Path(stage_dir)
    stage.mkdir(parents=True, exist_ok=True)
    staged = stage / f"{digest}-{source.name}"
    if not staged.is_symlink():
        staged.symlink_to(resolved)
    if not _indexes_current(staged, resolved, index_suffixes):
        logger.info("Indexing %s via staged copy %s (input directory is read-only)", source, staged)
        _remove_indexes(staged, index_suffixes)
        build(staged)
    return staged


def ensure_blow5_index(blow5: PathLike, stage_dir: PathLike) -> Path:
    """Make sure a BLOW5 file has a ``.idx``; return the path workers should open.

    Parameters
    ----------
    blow5 : str or pathlib.Path
        Signal file.
    stage_dir : str or pathlib.Path
        Directory used only when ``blow5``'s directory is not writable.

    Returns
    -------
    pathlib.Path
        ``blow5`` itself, or a symlink to it in ``stage_dir`` that has an index.
    """
    return _ensure_index(blow5, stage_dir, (".idx",), _build_blow5_index)


def ensure_fasta_index(fasta: PathLike, stage_dir: PathLike) -> Path:
    """Make sure a FASTA file has a ``.fai``; return the path workers should open.

    Parameters
    ----------
    fasta : str or pathlib.Path
        Reference FASTA (uncompressed or bgzip-compressed).
    stage_dir : str or pathlib.Path
        Directory used only when ``fasta``'s directory is not writable.

    Returns
    -------
    pathlib.Path
        ``fasta`` itself, or a symlink to it in ``stage_dir`` that has an index
        (``.fai``, plus ``.gzi`` for a bgzip-compressed file).
    """
    with open(fasta, "rb") as fh:
        compressed = fh.read(2) == b"\x1f\x8b"
    suffixes = (".fai", ".gzi") if compressed else (".fai",)
    return _ensure_index(fasta, stage_dir, suffixes, _build_fasta_index)
