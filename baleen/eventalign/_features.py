"""Per-read, per-position features for the single-molecule model.

The DTW scoring path keeps only distance matrices.  The single-molecule
model also needs, for every read and reference position:

- signal level features: mean, standard deviation and number of samples of
  the read's (pore-model scaled) samples at the position;
- the read's median DTW distance to the control reads, from a second DTW
  pass on 5-sample block means (denoised; the same padded windows);
- base-calling observations from the BAM alignment: match / mismatch /
  deletion, an "insertion after this base" flag, and the base quality.

Everything is stored in dense ``reads x positions`` arrays over the covered
span of the contig, native reads first, so the per-site model can slice
windows around a position cheaply.

Public API
----------
- ``ReadFeatureTable``
- ``signal_features(...)``, ``basecall_observations(...)``
- ``block_mean(signal, k)``, ``distance_to_control(matrix, n_native)``
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

import numpy as np
from numpy.typing import NDArray

from baleen.eventalign._signal import PositionSignals

# Alignment-state codes in ``ReadFeatureTable.code``.
CODE_NONE = -1
CODE_MATCH = 0
CODE_MISMATCH = 1
CODE_DELETION = 2
QUAL_NONE = 255

_CIGAR_M, _CIGAR_I, _CIGAR_D, _CIGAR_N, _CIGAR_S, _CIGAR_H, _CIGAR_P, _CIGAR_EQ, _CIGAR_X = range(9)


@dataclass
class ReadFeatureTable:
    """Per-read features of one contig.

    Rows are reads (native first, then control), columns are reference
    positions ``pos_offset + 1 .. pos_offset + n_columns`` (1-based, the
    same coordinates as ``PositionResult.position``).  Missing values are
    NaN (float arrays), ``CODE_NONE`` (``code``) and ``QUAL_NONE``
    (``qual``).
    """

    read_names: list[str]
    is_native: NDArray[np.bool_]
    pos_offset: int
    ev_mean: NDArray[np.float32]
    ev_sd: NDArray[np.float32]
    ev_dwell: NDArray[np.float32]
    code: NDArray[np.int8]
    ins: NDArray[np.int8]
    qual: NDArray[np.uint8]
    d2c_bm5: Optional[NDArray[np.float32]] = None
    # (is_native, read name) -> row.  Read names are scoped to their input,
    # so the same name may appear once per condition.
    row_of: dict[tuple[bool, str], int] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if not self.row_of:
            self.row_of = {
                (bool(native), name): i
                for i, (native, name) in enumerate(zip(self.is_native, self.read_names))
            }

    @property
    def n_columns(self) -> int:
        return int(self.ev_mean.shape[1])

    def column(self, position: int) -> int:
        """Column index of a 1-based reference position (may be out of range)."""
        return position - 1 - self.pos_offset


def block_mean(signal: NDArray[np.float32], k: int = 5) -> NDArray[np.float32]:
    """Means of consecutive non-overlapping blocks of ``k`` samples.

    A trailing partial block is dropped; a signal shorter than ``k`` becomes
    its single mean.
    """
    n = (len(signal) // k) * k
    if n < k:
        return np.array([float(np.mean(signal))], dtype=np.float32) if len(signal) else signal.astype(np.float32)
    return signal[:n].reshape(-1, k).mean(axis=1).astype(np.float32)


def distance_to_control(matrix: NDArray[np.float64], n_native: int) -> NDArray[np.float64]:
    """Per-read median distance to the control reads.

    Native reads use all control reads; control reads use the other control
    reads (leave-one-out).  A lone control read gets NaN.
    """
    d = np.asarray(matrix, dtype=np.float64)
    out = np.full(len(d), np.nan)
    if len(d) > n_native:
        out[:n_native] = np.median(d[:n_native, n_native:], axis=1)
        ctrl = d[n_native:, n_native:].copy()
        if len(ctrl) > 1:
            np.fill_diagonal(ctrl, np.nan)
            out[n_native:] = np.nanmedian(ctrl, axis=1)
    return out


def _covered_span(by_pos: Sequence[Mapping[int, PositionSignals]]) -> tuple[int, int]:
    positions = [p for m in by_pos for p in m]
    return (min(positions), max(positions)) if positions else (1, 0)


def signal_features(
    native_by_pos: Mapping[int, PositionSignals],
    ivt_by_pos: Mapping[int, PositionSignals],
    native_reads: Sequence[str],
    ivt_reads: Sequence[str],
) -> ReadFeatureTable:
    """Build a table with the signal-level features (base-calling arrays empty).

    Parameters
    ----------
    native_by_pos, ivt_by_pos : mapping of position -> PositionSignals
        Per-position signals of each condition.
    native_reads, ivt_reads : sequence of str
        Row order (reads without any signal are dropped).

    Returns
    -------
    ReadFeatureTable
        Rows: native reads then control reads that have signal somewhere.
    """
    have_nat = {n for ps in native_by_pos.values() for n in ps.read_signals}
    have_ivt = {n for ps in ivt_by_pos.values() for n in ps.read_signals}
    nat = [n for n in dict.fromkeys(native_reads) if n in have_nat]
    ivt = [n for n in dict.fromkeys(ivt_reads) if n in have_ivt]
    names = nat + ivt
    lo, hi = _covered_span([native_by_pos, ivt_by_pos])
    n_cols = max(hi - lo + 1, 0)
    shape = (len(names), n_cols)
    table = ReadFeatureTable(
        read_names=names,
        is_native=np.array([True] * len(nat) + [False] * len(ivt), dtype=bool),
        pos_offset=lo - 1,
        ev_mean=np.full(shape, np.nan, dtype=np.float32),
        ev_sd=np.full(shape, np.nan, dtype=np.float32),
        ev_dwell=np.full(shape, np.nan, dtype=np.float32),
        code=np.full(shape, CODE_NONE, dtype=np.int8),
        ins=np.zeros(shape, dtype=np.int8),
        qual=np.full(shape, QUAL_NONE, dtype=np.uint8),
    )
    for native, by_pos in ((True, native_by_pos), (False, ivt_by_pos)):
        for pos, ps in by_pos.items():
            col = table.column(pos)
            for name, sig in ps.read_signals.items():
                row = table.row_of.get((native, name))
                if row is None or len(sig) == 0:
                    continue
                table.ev_mean[row, col] = float(np.mean(sig))
                table.ev_sd[row, col] = float(np.std(sig))
                table.ev_dwell[row, col] = float(len(sig))
    return table


def basecall_observations(
    table: ReadFeatureTable,
    reads: Sequence[Any],
    ref_seq: str,
    *,
    native: bool,
) -> None:
    """Fill ``table.code/ins/qual`` from the reads' alignments (in place).

    Parameters
    ----------
    table : ReadFeatureTable
        Target table; reads not in it are ignored.
    reads : sequence of pysam.AlignedSegment
        Alignments of one condition's reads (one record per read name).
    ref_seq : str
        Reference sequence of the contig.
    native : bool
        Which condition ``reads`` belong to.
    """
    ref = ref_seq.upper().replace("U", "T")
    n_cols = table.n_columns
    off = table.pos_offset
    for read in reads:
        row = table.row_of.get((native, read.query_name))
        if row is None or read.is_unmapped or not read.cigartuples:
            continue
        seq = read.query_sequence or ""
        quals = read.query_qualities
        qpos = 0
        rpos = read.reference_start
        last_ref_col: Optional[int] = None
        for op, length in read.cigartuples:
            if op in (_CIGAR_M, _CIGAR_EQ, _CIGAR_X):
                for i in range(length):
                    col = rpos + i - off
                    if 0 <= col < n_cols and qpos + i < len(seq):
                        base = seq[qpos + i].upper()
                        ref_base = ref[rpos + i] if rpos + i < len(ref) else "N"
                        table.code[row, col] = CODE_MATCH if base == ref_base else CODE_MISMATCH
                        if quals is not None:
                            table.qual[row, col] = min(int(quals[qpos + i]), QUAL_NONE - 1)
                last_ref_col = rpos + length - 1 - off
                qpos += length
                rpos += length
            elif op == _CIGAR_I:
                if last_ref_col is not None and 0 <= last_ref_col < n_cols:
                    table.ins[row, last_ref_col] = 1
                qpos += length
            elif op == _CIGAR_D:
                for i in range(length):
                    col = rpos + i - off
                    if 0 <= col < n_cols:
                        table.code[row, col] = CODE_DELETION
                last_ref_col = rpos + length - 1 - off
                rpos += length
            elif op == _CIGAR_N:
                rpos += length
                last_ref_col = None
            elif op == _CIGAR_S:
                qpos += length
            # H and P consume neither query nor reference
