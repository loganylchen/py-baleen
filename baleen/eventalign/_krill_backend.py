"""krill signal backend: in-memory event alignment instead of ``f5c eventalign``.

krill (https://github.com/loganylchen/krill-dist) aligns each read's raw
signal to the read's **own** basecalled sequence and returns per-event
numpy arrays.  This module projects those events onto the reference through
the BAM alignment and produces the same ``dict[int, PositionSignals]``
contract as :func:`baleen.eventalign._signal.group_signals_by_position`:

- keys are 1-based reference coordinates of the k-mer centre;
- ``reference_kmer`` is the reference k-mer (length 5 for RNA002, 9 for
  RNA004) taken from the FASTA;
- each read's samples at a position are its events' samples concatenated in
  acquisition order (ascending ``start_idx``), scaled to pore-model space
  like ``f5c eventalign --scale-events --samples``:
  ``((raw + offset) * range / digitisation - shift) / scale``.

Events whose read base is not aligned to a reference base (insertions, soft
clips) are dropped; reference bases deleted in the read get no samples from
that read.  Only forward-strand primary records with a full query sequence
are usable (reverse, hard-clipped and sequence-less records are skipped).

krill is not on PyPI under that name (the PyPI ``krill`` is an unrelated
package); install it from its own index, see :data:`KRILL_INSTALL_HINT`.

Public API
----------
- ``check_krill()``
- ``extract_contig_signals_krill(reads, contig, ref_seq, blow5, ...)``
"""

from __future__ import annotations

from collections import OrderedDict
import importlib
import logging
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
from numpy.typing import NDArray

from baleen.eventalign._chemistry import KMER_LENGTH
from baleen.eventalign._signal import PositionSignals

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]

KRILL_MIN_VERSION = (0, 1, 8)
KRILL_MAX_VERSION = (0, 2)  # exclusive
KRILL_INSTALL_HINT = (
    "Install krill from its own package index (not PyPI, whose 'krill' is an "
    "unrelated project):\n"
    "  pip install krill --no-deps --index-url https://loganylchen.github.io/krill-dist/simple/\n"
    "krill provides wheels for Python 3.10-3.12 on Linux x86_64.  Alternatively "
    "use --signal-backend f5c."
)

_CIGAR_HARD_CLIP = 5
_VALID_BASES = frozenset("ACGTUacgtu")
_ALIGNERS: dict[tuple[str, int], Any] = {}


def _parse_version(text: str) -> tuple[int, ...]:
    parts = []
    for piece in text.split("+")[0].split("."):
        digits = "".join(ch for ch in piece if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def check_krill() -> str:
    """Verify that a compatible krill is importable; return its version.

    Raises
    ------
    RuntimeError
        If krill is missing, is the unrelated PyPI package, or has an
        unsupported version.
    """
    from importlib import metadata

    try:
        version = metadata.version("krill")
        krill = importlib.import_module("krill")
    except (metadata.PackageNotFoundError, ImportError) as exc:
        raise RuntimeError(f"krill is not installed.\n{KRILL_INSTALL_HINT}") from exc
    if not hasattr(krill, "Aligner"):
        raise RuntimeError(
            f"The installed 'krill' ({version}) is not the nanopore aligner "
            f"(no krill.Aligner).\n{KRILL_INSTALL_HINT}"
        )
    parsed = _parse_version(version)
    if not (KRILL_MIN_VERSION <= parsed < KRILL_MAX_VERSION):
        raise RuntimeError(
            f"krill {version} is not supported; need >= "
            f"{'.'.join(map(str, KRILL_MIN_VERSION))} and < "
            f"{'.'.join(map(str, KRILL_MAX_VERSION))}.\n{KRILL_INSTALL_HINT}"
        )
    return version


def _get_aligner(chemistry: str, num_thread: int) -> Any:
    """One CPU aligner per (chemistry, threads) per process (spawn-safe cache)."""
    key = (chemistry, int(num_thread))
    if key not in _ALIGNERS:
        krill = importlib.import_module("krill")
        _ALIGNERS[key] = krill.Aligner(
            pore=chemistry,
            use_gpu=False,
            hmm_confidence=False,
            num_thread=int(num_thread),
        )
    return _ALIGNERS[key]


def _usable(read: Any, kmer_len: int) -> bool:
    if read.is_unmapped or read.is_reverse or read.is_secondary or read.is_supplementary:
        return False
    seq = read.query_sequence
    if not seq or len(seq) < kmer_len or not set(seq) <= _VALID_BASES:
        return False
    cigar = read.cigartuples or []
    return not any(op == _CIGAR_HARD_CLIP for op, _ in cigar)


def _query_to_ref(read: Any) -> NDArray[np.int64]:
    """0-based reference position of each query base (-1 if not aligned to one)."""
    q2r = np.full(len(read.query_sequence), -1, dtype=np.int64)
    pairs = read.get_aligned_pairs(matches_only=True)
    if pairs:
        arr = np.asarray(pairs, dtype=np.int64)
        q2r[arr[:, 0]] = arr[:, 1]
    return q2r


def _signal_ok(signal: Any) -> bool:
    return signal is not None and len(signal) > 0 and bool(np.all(np.isfinite(signal)))


def _align_batch(aligner: Any, inputs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Align ``inputs``; on a per-call ``ValueError`` (one invalid read fails the
    whole call) split the batch until the offending read is isolated and dropped."""
    if not inputs:
        return []
    try:
        return list(aligner.align(inputs))
    except ValueError as exc:
        if len(inputs) == 1:
            logger.warning("krill rejected read %s: %s", inputs[0]["read_id"], exc)
            return []
        mid = len(inputs) // 2
        return _align_batch(aligner, inputs[:mid]) + _align_batch(aligner, inputs[mid:])


def _fetch_signals(handle: Any, names: list[str]) -> dict[str, dict[str, Any]]:
    # get_read_list returns None for an id missing from the file.  (The
    # multi-threaded get_read_list_multi terminates the process instead.)
    records: dict[str, dict[str, Any]] = {}
    for rec in handle.get_read_list(names, pA=False):
        if rec is not None:
            records[rec["read_id"]] = rec
    return records


def extract_contig_signals_krill(
    reads: Sequence[Any],
    contig: str,
    ref_seq: str,
    blow5: PathLike,
    *,
    chemistry: str,
    num_thread: int = 1,
    batch_size: int = 96,
    aligner: Optional[Any] = None,
) -> dict[int, PositionSignals]:
    """Per-position signals for one contig and one condition, via krill.

    Parameters
    ----------
    reads : sequence of pysam.AlignedSegment
        The selected reads of this contig (see
        :func:`baleen.eventalign._bam.select_contig_reads`).
    contig : str
        Contig name (stored on every :class:`PositionSignals`).
    ref_seq : str
        Reference sequence of the contig.
    blow5 : str or pathlib.Path
        Indexed signal file containing the reads.
    chemistry : {"rna002", "rna004"}
        Pore model.
    num_thread : int
        Threads for krill alignment.
    batch_size : int
        Reads per krill call (bounds memory held as raw signal).
    aligner : object, optional
        A ``krill.Aligner`` to use instead of the per-process cached one.

    Returns
    -------
    dict[int, PositionSignals]
        Keyed by the 1-based reference coordinate of the k-mer centre.
    """
    if chemistry not in KMER_LENGTH:
        raise ValueError(f"Unknown chemistry {chemistry!r}; expected one of {sorted(KMER_LENGTH)}")
    kmer_len = KMER_LENGTH[chemistry]
    half = kmer_len // 2
    ref = ref_seq.upper().replace("U", "T")
    ref_len = len(ref)
    if aligner is None:
        aligner = _get_aligner(chemistry, num_thread)

    usable = [r for r in reads if _usable(r, kmer_len)]
    n_skipped_reads = len(reads) - len(usable)

    pyslow5 = importlib.import_module("pyslow5")
    handle = pyslow5.Open(str(blow5), "r")
    # position (0-based centre) -> read name -> list of (start_idx, samples)
    chunks: dict[int, "OrderedDict[str, list[tuple[int, NDArray[np.float32]]]]"] = {}
    n_no_signal = n_failed = n_aligned = 0
    try:
        for b0 in range(0, len(usable), max(1, batch_size)):
            batch = usable[b0:b0 + batch_size]
            records = _fetch_signals(handle, [r.query_name for r in batch])
            inputs: list[dict[str, Any]] = []
            for i, read in enumerate(batch):
                rec = records.get(read.query_name)
                signal = None if rec is None else np.asarray(rec["signal"], dtype=np.float32)
                if rec is None or not _signal_ok(signal):
                    n_no_signal += 1
                    continue
                inputs.append({
                    "read_id": read.query_name,
                    "label": i,
                    "sequence": read.query_sequence,
                    "signal": signal,
                    "digitisation": float(rec["digitisation"]),
                    "offset": float(rec["offset"]),
                    "range": float(rec["range"]),
                    "sample_rate": float(rec["sampling_rate"]),
                })
            by_label = {d["label"]: d for d in inputs}
            for res in _align_batch(aligner, inputs):
                if res.get("status", 1) != 0 or len(res["position"]) == 0:
                    n_failed += 1
                    continue
                n_aligned += 1
                inp = by_label[res["label"]]
                read = batch[res["label"]]
                _add_read_events(chunks, read, inp, res, half, ref, ref_len)
    finally:
        handle.close()

    out: dict[int, PositionSignals] = {}
    for pos0 in sorted(chunks):
        per_read = chunks[pos0]
        kmer = ref[pos0 - half:pos0 + half + 1]
        ps = PositionSignals(contig=contig, position=pos0 + 1, reference_kmer=kmer, read_signals={})
        for name, parts in per_read.items():
            parts.sort(key=lambda t: t[0])
            ps.read_signals[name] = np.concatenate([p[1] for p in parts]).astype(np.float32, copy=False)
            ps.read_names.append(name)
        out[pos0 + 1] = ps

    logger.info(
        "    krill %s: %d reads (%d unusable, %d without signal, %d failed) -> %d aligned, %d positions",
        contig, len(reads), n_skipped_reads, n_no_signal, n_failed, n_aligned, len(out),
    )
    return out


def _add_read_events(
    chunks: dict[int, "OrderedDict[str, list[tuple[int, NDArray[np.float32]]]]"],
    read: Any,
    inp: dict[str, Any],
    res: dict[str, Any],
    half: int,
    ref: str,
    ref_len: int,
) -> None:
    """Project one read's krill events onto reference positions."""
    signal = inp["signal"]
    scale = float(res["scale"])
    shift = float(res["shift"])
    pa_per_adc = inp["range"] / inp["digitisation"]
    norm = ((signal + inp["offset"]) * pa_per_adc - shift) / scale

    q2r = _query_to_ref(read)
    pos = np.asarray(res["position"], dtype=np.int64)
    start = np.asarray(res["start_idx"], dtype=np.int64)
    end = np.asarray(res["end_idx"], dtype=np.int64)
    states = res.get("hmm_state")

    in_read = (pos >= 0) & (pos < len(q2r))
    ref0 = np.full(len(pos), -1, dtype=np.int64)
    ref0[in_read] = q2r[pos[in_read]]
    keep = (ref0 >= half) & (ref0 < ref_len - half) & (end > start) & (start >= 0) & (end <= len(signal))
    if states is not None:
        keep &= np.array([s in ("M", "E") for s in states], dtype=bool)

    name = read.query_name
    for r0, s, e in zip(ref0[keep], start[keep], end[keep]):
        kmer = ref[r0 - half:r0 + half + 1]
        if not set(kmer) <= {"A", "C", "G", "T"}:
            continue
        per_read = chunks.setdefault(int(r0), OrderedDict())
        per_read.setdefault(name, []).append((int(s), norm[s:e]))
