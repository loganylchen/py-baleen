"""BAM utilities for eventalign preprocessing.

This module provides helpers for validating indexed BAM files, collecting
per-contig mapping/depth statistics, filtering contigs by depth criteria, and
splitting BAMs into per-contig temporary BAM files.
"""

from __future__ import annotations

from collections.abc import Generator
import dataclasses
from enum import Enum
import importlib
import logging
from pathlib import Path
import tempfile
import time
from typing import Any, Literal, Optional, Protocol, Union, cast

import numpy as np


class _AlignedSegmentProtocol(Protocol):
    is_unmapped: bool
    is_secondary: bool
    is_supplementary: bool
    mapping_quality: int
    query_name: Optional[str]


class _IndexStatProtocol(Protocol):
    contig: str
    mapped: int


class _AlignmentHeaderProtocol(Protocol):
    def to_dict(self) -> dict[str, object]: ...


class _AlignmentFileProtocol(Protocol):
    references: tuple[str, ...]
    nreferences: int
    mapped: int
    unmapped: int
    header: _AlignmentHeaderProtocol

    def __enter__(self) -> _AlignmentFileProtocol: ...
    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None: ...
    def has_index(self) -> bool: ...
    def get_index_statistics(self) -> list[_IndexStatProtocol]: ...
    def get_reference_length(self, contig: str) -> int: ...
    def fetch(self, contig: str) -> Generator[_AlignedSegmentProtocol, None, None]: ...
    def count_coverage(
        self,
        contig: str,
        start: int,
        end: int,
        quality_threshold: int = 0,
        read_callback: object = "all",
    ) -> tuple[object, object, object, object]: ...
    def write(self, read: _AlignedSegmentProtocol) -> None: ...


class _PysamModule(Protocol):
    def AlignmentFile(
        self,
        filename: str,
        mode: str,
        header: dict[str, object] | None = None,
    ) -> _AlignmentFileProtocol: ...

    def sort(self, *args: str) -> None: ...
    def index(self, filename: str) -> None: ...


pysam = cast(_PysamModule, cast(object, importlib.import_module("pysam")))

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]


class FilterReason(Enum):
    """Reason describing why a contig passed or failed filtering."""

    PASSED = "passed"
    LOW_DEPTH_NATIVE = "low_depth_native"
    LOW_DEPTH_IVT = "low_depth_ivt"
    LOW_DEPTH_BOTH = "low_depth_both"
    MISSING_IN_NATIVE = "missing_in_native"
    MISSING_IN_IVT = "missing_in_ivt"
    NO_MAPPED_READS_NATIVE = "no_mapped_reads_native"
    NO_MAPPED_READS_IVT = "no_mapped_reads_ivt"


@dataclasses.dataclass
class ContigStats:
    """Per-contig mapping statistics.

    Parameters
    ----------
    contig : str
        Contig/transcript identifier.
    mapped_reads : int
        Number of mapped reads contributing to the contig.
    mean_depth : float
        Mean base-level depth over the full contig length.
    """

    contig: str
    mapped_reads: int
    mean_depth: float


@dataclasses.dataclass
class ContigFilterResult:
    """Outcome of filtering a contig between native and IVT datasets.

    Parameters
    ----------
    contig : str
        Contig/transcript identifier.
    passed : bool
        Whether this contig passed all filter criteria.
    reason : FilterReason
        Detailed reason for pass/fail status.
    native_stats : ContigStats, optional
        Native BAM contig statistics when available.
    ivt_stats : ContigStats, optional
        IVT BAM contig statistics when available.
    """

    contig: str
    passed: bool
    reason: FilterReason
    native_stats: Optional[ContigStats] = None
    ivt_stats: Optional[ContigStats] = None


def validate_bam(bam_path: PathLike) -> None:
    """Validate that a BAM exists and is indexed.

    Parameters
    ----------
    bam_path : str or pathlib.Path
        Path to BAM file.

    Raises
    ------
    FileNotFoundError
        If the BAM file does not exist.
    ValueError
        If the BAM is not indexed.
    """
    bam_path = Path(bam_path)
    if not bam_path.exists():
        raise FileNotFoundError(f"BAM file not found: {bam_path}")

    with pysam.AlignmentFile(str(bam_path), "rb") as bam:
        has_index = bam.has_index()
        if not has_index:
            bai_candidates = [
                Path(f"{bam_path}.bai"),
                bam_path.with_suffix(".bai"),
            ]
            has_index = any(candidate.exists() for candidate in bai_candidates)

        if not has_index:
            raise ValueError(f"BAM file is not indexed: {bam_path}")

        logger.info(
            "Validated BAM %s (references=%d, mapped=%d, unmapped=%d)",
            bam_path,
            bam.nreferences,
            bam.mapped,
            bam.unmapped,
        )


def _read_passes_filters(
    read: _AlignedSegmentProtocol,
    *,
    primary_only: bool,
    min_mapq: int,
    allowed_reads: Optional[set[str]] = None,
) -> bool:
    """Return True if read satisfies primary/MAPQ filters.

    When *allowed_reads* is given, the read's ``query_name`` must also be
    a member of that set (used to enforce the BAM ∩ FASTQ ∩ BLOW5 read-id
    intersection upstream).
    """
    if read.is_unmapped:
        return False
    if primary_only and (read.is_secondary or read.is_supplementary):
        return False
    if read.mapping_quality < min_mapq:
        return False
    if allowed_reads is not None and read.query_name not in allowed_reads:
        return False
    return True


def get_contig_stats(
    bam_path: PathLike,
    *,
    min_mapq: int = 0,
    primary_only: bool = True,
    allowed_reads: Optional[set[str]] = None,
    _validated: bool = False,
) -> dict[str, ContigStats]:
    """Collect mapped-read and mean-depth statistics per contig.

    Parameters
    ----------
    bam_path : str or pathlib.Path
        Path to input BAM file.
    min_mapq : int, optional
        Minimum read mapping quality to include.
    primary_only : bool, optional
        If ``True``, include only primary alignments.
    allowed_reads : set of str, optional
        If given, only reads whose ``query_name`` belongs to this set
        contribute to per-contig statistics.  This makes ``min_depth``
        downstream filtering intersection-aware: a contig that loses
        its support after BAM ∩ FASTQ ∩ BLOW5 will fall below
        ``min_depth`` instead of being scheduled for an eventalign run
        that produces nothing.

    Returns
    -------
    dict of str to ContigStats
        Mapping of contig name to statistics.
        Contigs with zero mapped reads after filtering are omitted.
    """
    bam_path = Path(bam_path)
    if not _validated:
        validate_bam(bam_path)

    stats: dict[str, ContigStats] = {}
    t0 = time.perf_counter()

    # When restricting by an allowed-reads set we cannot trust the bgzf
    # index counts (they do not know about the intersection), so we
    # always walk the fetch() iterator.
    force_scan = allowed_reads is not None

    with pysam.AlignmentFile(str(bam_path), "rb") as bam:
        index_stats = {item.contig: item for item in bam.get_index_statistics()}
        n_refs = len(bam.references)
        logger.debug("  Scanning %d reference contigs in %s", n_refs, bam_path)

        for ref_idx, contig in enumerate(bam.references, 1):
            contig_len = bam.get_reference_length(contig)
            if contig_len <= 0:
                continue

            idx_entry = index_stats.get(contig)
            total_mapped = idx_entry.mapped if idx_entry is not None else 0
            if total_mapped <= 0:
                continue

            if force_scan or primary_only or min_mapq > 0:
                mapped_reads = 0
                for read in bam.fetch(contig=contig):
                    if _read_passes_filters(
                        read,
                        primary_only=primary_only,
                        min_mapq=min_mapq,
                        allowed_reads=allowed_reads,
                    ):
                        mapped_reads += 1
            else:
                mapped_reads = total_mapped

            if mapped_reads <= 0:
                continue

            def _coverage_read_callback(read: _AlignedSegmentProtocol) -> bool:
                return _read_passes_filters(
                    read,
                    primary_only=primary_only,
                    min_mapq=min_mapq,
                    allowed_reads=allowed_reads,
                )

            cov_a, cov_c, cov_g, cov_t = bam.count_coverage(
                contig=contig,
                start=0,
                end=contig_len,
                quality_threshold=0,
                read_callback=_coverage_read_callback,
            )
            depth = (
                np.asarray(cov_a, dtype=np.int64)
                + np.asarray(cov_c, dtype=np.int64)
                + np.asarray(cov_g, dtype=np.int64)
                + np.asarray(cov_t, dtype=np.int64)
            )
            mean_depth = float(np.mean(depth))

            stats[contig] = ContigStats(
                contig=contig,
                mapped_reads=mapped_reads,
                mean_depth=mean_depth,
            )

    logger.info(
        "Computed contig stats for %d contigs in %s (%.1fs)",
        len(stats), bam_path, time.perf_counter() - t0,
    )
    return stats


def filter_contigs(
    native_stats: dict[str, ContigStats],
    ivt_stats: dict[str, ContigStats],
    *,
    min_depth: float = 15.0,
    depth_mode: Literal["mean_coverage", "read_count"] = "read_count",
) -> tuple[list[str], list[ContigFilterResult]]:
    """Filter contigs using presence, mapped-read, and depth constraints.

    Parameters
    ----------
    native_stats : dict of str to ContigStats
        Per-contig stats computed from native BAM.
    ivt_stats : dict of str to ContigStats
        Per-contig stats computed from IVT BAM.
    min_depth : float, optional
        Minimum depth metric required in each dataset. Interpretation depends
        on ``depth_mode``.
    depth_mode : {"mean_coverage", "read_count"}, optional
        How ``min_depth`` is interpreted.
        ``"read_count"`` (default) requires ``ContigStats.mapped_reads`` to
        be at least ``min_depth``; useful when a contig has localised high
        coverage but long zero-coverage stretches that would otherwise
        disqualify it under the mean-coverage criterion.
        ``"mean_coverage"`` requires ``ContigStats.mean_depth`` — the
        per-base coverage averaged over every position of the contig
        (including zero-coverage positions) — to be at least ``min_depth``.

    Returns
    -------
    tuple[list[str], list[ContigFilterResult]]
        Passed contig names (sorted) and filter results for all contigs.
    """
    if depth_mode not in ("mean_coverage", "read_count"):
        raise ValueError(
            f"depth_mode must be 'mean_coverage' or 'read_count', got {depth_mode!r}"
        )
    all_contigs = sorted(set(native_stats) | set(ivt_stats))
    results: list[ContigFilterResult] = []
    passed: list[str] = []

    for contig in all_contigs:
        native = native_stats.get(contig)
        ivt = ivt_stats.get(contig)

        if native is None:
            results.append(
                ContigFilterResult(
                    contig=contig,
                    passed=False,
                    reason=FilterReason.MISSING_IN_NATIVE,
                    native_stats=None,
                    ivt_stats=ivt,
                )
            )
            continue

        if ivt is None:
            results.append(
                ContigFilterResult(
                    contig=contig,
                    passed=False,
                    reason=FilterReason.MISSING_IN_IVT,
                    native_stats=native,
                    ivt_stats=None,
                )
            )
            continue

        if native.mapped_reads <= 0:
            results.append(
                ContigFilterResult(
                    contig=contig,
                    passed=False,
                    reason=FilterReason.NO_MAPPED_READS_NATIVE,
                    native_stats=native,
                    ivt_stats=ivt,
                )
            )
            continue

        if ivt.mapped_reads <= 0:
            results.append(
                ContigFilterResult(
                    contig=contig,
                    passed=False,
                    reason=FilterReason.NO_MAPPED_READS_IVT,
                    native_stats=native,
                    ivt_stats=ivt,
                )
            )
            continue

        if depth_mode == "read_count":
            native_metric: float = float(native.mapped_reads)
            ivt_metric: float = float(ivt.mapped_reads)
        else:  # "mean_coverage"
            native_metric = native.mean_depth
            ivt_metric = ivt.mean_depth

        native_low = native_metric < min_depth
        ivt_low = ivt_metric < min_depth
        if native_low and ivt_low:
            reason = FilterReason.LOW_DEPTH_BOTH
        elif native_low:
            reason = FilterReason.LOW_DEPTH_NATIVE
        elif ivt_low:
            reason = FilterReason.LOW_DEPTH_IVT
        else:
            reason = FilterReason.PASSED

        passed_flag = reason == FilterReason.PASSED
        if passed_flag:
            passed.append(contig)

        results.append(
            ContigFilterResult(
                contig=contig,
                passed=passed_flag,
                reason=reason,
                native_stats=native,
                ivt_stats=ivt,
            )
        )

    passed.sort()
    logger.info(
        "%d/%d contigs passed filtering (min_depth=%s, depth_mode=%s)",
        len(passed),
        len(all_contigs),
        min_depth,
        depth_mode,
    )
    return passed, results


def select_contig_reads(
    bam_path: PathLike,
    contig: str,
    *,
    primary_only: bool = True,
    min_mapq: int = 0,
    max_reads: Optional[int] = None,
    allowed_reads: Optional[set[str]] = None,
    _validated: bool = False,
) -> tuple[list[Any], dict[str, Any]]:
    """Return the reads of one contig that the pipeline analyses.

    Applies the primary / MAPQ / allowed-read filters, then (if
    ``max_reads`` is set and exceeded) a reproducible subsample with a
    fixed seed.  Every signal backend uses this, so all of them see the
    same reads.

    Parameters
    ----------
    bam_path : str or pathlib.Path
        Path to an indexed source BAM file.
    contig : str
        Contig name to extract.
    primary_only : bool, optional
        If ``True``, include only primary alignments.
    min_mapq : int, optional
        Minimum read mapping quality to include.
    max_reads : int, optional
        Subsample to at most this many reads (seed 42, order preserved).
    allowed_reads : set of str, optional
        Restrict to reads whose ``query_name`` is in this set.  Applied
        *before* the subsample, so the subsample is always a subset of the
        allowed reads.

    Returns
    -------
    tuple[list[pysam.AlignedSegment], dict]
        The selected reads in coordinate order, and the BAM header as a
        dict.
    """
    bam_path = Path(bam_path)
    if not _validated:
        validate_bam(bam_path)

    with pysam.AlignmentFile(str(bam_path), "rb") as in_bam:
        if contig not in in_bam.references:
            raise ValueError(f"Contig '{contig}' not found in BAM: {bam_path}")

        header_dict = in_bam.header.to_dict()

        # `bam.fetch()` on an indexed BAM returns reads in coordinate order
        # (validate_bam upstream guarantees the index is present).
        reads = [
            r for r in in_bam.fetch(contig=contig)
            if _read_passes_filters(
                r,
                primary_only=primary_only,
                min_mapq=min_mapq,
                allowed_reads=allowed_reads,
            )
        ]

    if max_reads is not None and len(reads) > max_reads:
        n_before = len(reads)
        rng = np.random.default_rng(42)
        indices = np.sort(rng.choice(len(reads), max_reads, replace=False))
        reads = [reads[i] for i in indices]
        logger.info(
            "Subsampled %d → %d reads for contig %s",
            n_before, max_reads, contig,
        )
    return reads, header_dict


def split_bam_contig(
    bam_path: PathLike,
    contig: str,
    output_dir: PathLike,
    *,
    primary_only: bool = True,
    min_mapq: int = 0,
    max_reads: Optional[int] = None,
    allowed_reads: Optional[set[str]] = None,
    _validated: bool = False,
) -> Path:
    """Extract one contig into a sorted and indexed BAM.

    Parameters
    ----------
    bam_path : str or pathlib.Path
        Path to source BAM file.
    contig : str
        Contig name to extract.
    output_dir : str or pathlib.Path
        Output directory where ``<contig>.bam`` is written.
    primary_only : bool, optional
        If ``True``, include only primary alignments.
    min_mapq : int, optional
        Minimum read mapping quality to include.
    allowed_reads : set of str, optional
        Restrict the slice to reads whose ``query_name`` is a member of
        this set.  Applied *before* the ``max_reads`` subsample so the
        downsampled read set is always a subset of the intersection.

    Returns
    -------
    pathlib.Path
        Path to sorted, indexed output BAM.
    """
    bam_path = Path(bam_path)
    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_bam = output_dir / f"{contig}.bam"

    t0 = time.perf_counter()
    reads, header_dict = select_contig_reads(
        bam_path,
        contig,
        primary_only=primary_only,
        min_mapq=min_mapq,
        max_reads=max_reads,
        allowed_reads=allowed_reads,
        _validated=_validated,
    )
    # `select_contig_reads` keeps coordinate order, so the output is
    # already sorted — no external `pysam.sort` needed.
    with pysam.AlignmentFile(str(out_bam), "wb", header=header_dict) as out:
        for read in reads:
            out.write(read)
    n_written = len(reads)

    pysam.index(str(out_bam))

    logger.info(
        "Extracted %d reads for contig %s into %s (%.1fs)",
        n_written, contig, out_bam, time.perf_counter() - t0,
    )
    return out_bam


def iter_contig_bams(
    bam_path: PathLike,
    contigs: list[str],
    *,
    primary_only: bool = True,
    min_mapq: int = 0,
    allowed_reads: Optional[set[str]] = None,
) -> Generator[tuple[str, Path], None, None]:
    """Yield temporary sorted/indexed BAMs for each contig and clean up eagerly.

    Parameters
    ----------
    bam_path : str or pathlib.Path
        Path to source BAM file.
    contigs : list of str
        Contigs to split.
    primary_only : bool, optional
        If ``True``, include only primary alignments.
    min_mapq : int, optional
        Minimum read mapping quality to include.

    Yields
    ------
    tuple[str, pathlib.Path]
        Contig name and temporary BAM path.
    """
    bam_path = Path(bam_path)
    validate_bam(bam_path)

    with tempfile.TemporaryDirectory(prefix="baleen-contig-bams-") as tmp_dir:
        tmp_path = Path(tmp_dir)
        for contig in contigs:
            contig_bam = split_bam_contig(
                bam_path,
                contig,
                tmp_path,
                primary_only=primary_only,
                min_mapq=min_mapq,
                allowed_reads=allowed_reads,
            )

            try:
                yield contig, contig_bam
            finally:
                bai_candidates = [
                    Path(f"{contig_bam}.bai"),
                    contig_bam.with_suffix(".bai"),
                ]
                for path in [contig_bam, *bai_candidates]:
                    if path.exists():
                        path.unlink()
