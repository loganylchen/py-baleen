"""Integrated read model: worker-side scoring and run-level finalisation.

With ``read_model="integrated"`` each contig worker fits the single-molecule
model at every position and computes the all-read statistics, in place of
the DTW / kNN / HMM stages (the raw-sample pairwise DTW is not computed).
Because the site gate and the p-value calibration need all sites of the run,
the worker writes *raw* per-contig files:

- ``<safe>.reads.npz``: per-read posteriors P(read modified | site modified)
  (written first);
- ``<safe>.raw.tsv``: one row per position with the raw statistics (with a
  header; its presence marks the contig complete for resume).

After all workers finish, :func:`finalise_run` fits one
:class:`~baleen.eventalign._calibration.Calibration`, writes
``calibration.json``, then each contig's final TSV slice and BAM slice.  A
read call is ``P(site modified) x P(read modified | site modified)`` (the ML
tag of the BAM), and the site columns shared with the DTW / HMM model are:

- ``pvalue`` / ``padj``: the calibrated combined test (BH over the run);
- ``mod_ratio``, ``ci_low``, ``ci_high``: fraction of native reads whose
  call exceeds ``mod_threshold``, with its Beta 95% interval;
- ``mean_p_mod``: mean call of the native reads;
- ``effect_size``: mean call of the native minus the control reads;
- ``stoichiometry``: ``P(site modified) x pi``, the expected fraction of
  modified native reads (``pi``, the mixture proportion given that the site
  is modified, is ``pi_sm``);
- ``n_native`` / ``n_ivt``: reads with signal at the site.

``mod_ratio`` ... ``stoichiometry`` are NaN where the model could not be
fitted (too few reads).  The extra columns are
:data:`~baleen.eventalign._aggregation.INTEGRATED_TSV_COLUMNS`.

Public API
----------
- ``MODEL_VERSION``, ``SCORING_VERSION``
- ``write_raw_outputs(...)``
- ``read_call_summaries(...)``
- ``finalise_run(...)``
"""

from __future__ import annotations

import csv
import json
import logging
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.stats import beta as beta_dist

from baleen.eventalign._aggregation import INTEGRATED_TSV_COLUMNS, _TSV_COLUMNS
from baleen.eventalign._calibration import apply_calibration, fit_calibration
from baleen.eventalign._single_molecule import score_contig
from baleen.eventalign._site_stats import site_statistics

if TYPE_CHECKING:
    from baleen.eventalign._pipeline import ContigResult

logger = logging.getLogger(__name__)

# Version of the run-level calibration (written to calibration.json; see
# baleen.eventalign._calibration for the history).  It is not part of the
# resume fingerprint: every run, resumed or not, calibrates from the raw files.
MODEL_VERSION = "sm-4"
# Version of the per-contig scoring that produces the raw files (features,
# single-molecule mixture, site tests).  Part of the resume fingerprint.
# Unchanged from model versions sm-2 and sm-3, whose raw files it accepts.
SCORING_VERSION = 1
# Layout of the raw per-contig files; part of the resume fingerprint, so a
# run started with another layout is rejected before any contig is processed.
RAW_FORMAT_VERSION = 2
RAW_EXTRA_COLUMNS = [
    "llr_sm", "pi_sm", "meanpost_diff", "z_feat", "z_dtw", "z_err", "n_sm_native", "n_sm_ivt",
]
RAW_SITE_COLUMNS = ["contig", "position", "kmer", "n_native", "n_ivt"]
RAW_COLUMNS = RAW_SITE_COLUMNS + RAW_EXTRA_COLUMNS
FINAL_COLUMNS = _TSV_COLUMNS + INTEGRATED_TSV_COLUMNS
RAW_SUFFIX = ".raw.tsv"
READS_SUFFIX = ".reads.npz"
CALIBRATION_FILENAME = "calibration.json"


def _fmt(v: float, spec: str) -> str:
    return "nan" if not np.isfinite(v) else format(v, spec)


def write_raw_outputs(
    contig_result: "ContigResult",
    per_contig_dir: Path,
    safe_name: str,
) -> tuple[Path, Path]:
    """Score one contig with the integrated model and write its raw files.

    Every position of ``contig_result.positions`` becomes a row (their
    distance matrices are not used).  Returns the raw TSV path and the
    per-read file path.
    """
    table = contig_result.features
    positions = sorted(contig_result.positions)
    if table is None and positions:
        raise ValueError("integrated read model needs ContigResult.features (collect_features=True)")
    if table is None:  # no usable signal positions: an empty (but complete) contig
        fits, stats = {}, {}
    else:
        fits = score_contig(table, positions)
        stats = site_statistics(table, fits, positions)

    per_contig_dir.mkdir(parents=True, exist_ok=True)
    reads_path = per_contig_dir / f"{safe_name}{READS_SUFFIX}"
    rows, pos, post = [], [], []
    for p, fit in fits.items():
        rows.append(fit.rows.astype(np.int32))
        pos.append(np.full(len(fit.rows), p, dtype=np.int32))
        post.append(fit.post.astype(np.float32))
    tmp = reads_path.with_name(reads_path.name + ".tmp.npz")
    np.savez_compressed(
        tmp,
        read_names=np.array(table.read_names if table is not None else [], dtype=object),
        is_native=table.is_native if table is not None else np.zeros(0, dtype=bool),
        row=np.concatenate(rows) if rows else np.zeros(0, np.int32),
        pos=np.concatenate(pos) if pos else np.zeros(0, np.int32),
        post=np.concatenate(post) if post else np.zeros(0, np.float32),
    )
    os.replace(tmp, reads_path)

    raw_path = per_contig_dir / f"{safe_name}{RAW_SUFFIX}"
    tmp = raw_path.with_suffix(raw_path.suffix + ".tmp")
    with tmp.open("w", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(RAW_COLUMNS)
        for p in positions:
            pr = contig_result.positions[p]
            st = stats.get(p)
            extra = ["nan"] * 6 + ["0", "0"] if st is None else [
                _fmt(st.llr_sm, ".6g"), _fmt(st.pi_sm, ".6f"), _fmt(st.meanpost_diff, ".6f"),
                _fmt(st.z_feat, ".6f"), _fmt(st.z_dtw, ".6f"), _fmt(st.z_err, ".6f"),
                str(st.n_sm_native), str(st.n_sm_ivt),
            ]
            writer.writerow([
                contig_result.contig, p, pr.reference_kmer, pr.n_native_reads, pr.n_ivt_reads,
            ] + extra)
    os.replace(tmp, raw_path)
    return raw_path, reads_path


def _read_raw(path: Path) -> tuple[list[list[str]], dict[str, np.ndarray]]:
    """Site columns (as written) and the numeric raw statistics of one contig."""
    with path.open(newline="") as fh:
        reader = csv.reader(fh, delimiter="\t")
        header = next(reader)
        if header != RAW_COLUMNS:
            raise ValueError(
                f"Unexpected columns in {path} (written by another baleen version?); "
                "delete the per_contig directory to recompute"
            )
        rows = [r for r in reader if r]
    n_site = len(RAW_SITE_COLUMNS)
    cols = {}
    for j, name in enumerate(RAW_EXTRA_COLUMNS):
        cols[name] = np.array([float(r[n_site + j]) for r in rows], dtype=np.float64)
    cols["position"] = np.array([int(r[1]) for r in rows], dtype=np.int64)
    return [r[:n_site] for r in rows], cols


def read_call_summaries(
    reads_npz: Path,
    positions: NDArray[np.int64],
    p_site: NDArray[np.float64],
    mod_threshold: float,
) -> dict[str, NDArray[np.float64]]:
    """Per-site summaries of the read calls ``P(site) x P(read | site)``.

    Parameters
    ----------
    reads_npz
        Per-read file of one contig (see :func:`write_raw_outputs`).
    positions, p_site
        The contig's site positions and their ``P(site modified)``.
    mod_threshold
        A read counts as modified when its call exceeds this.

    Returns
    -------
    dict
        ``mod_ratio``, ``ci_low``, ``ci_high``, ``mean_p_mod`` (native reads)
        and ``effect_size`` (native minus control mean call), one value per
        site; NaN where no read of the needed kind was scored.
    """
    n = len(positions)
    out = {k: np.full(n, np.nan) for k in ("mod_ratio", "ci_low", "ci_high", "mean_p_mod", "effect_size")}
    data = np.load(reads_npz, allow_pickle=True)
    post = data["post"].astype(np.float64)
    if n == 0 or len(post) == 0:
        return out
    order = np.argsort(positions, kind="stable")
    sorted_pos = positions[order]
    j = np.minimum(np.searchsorted(sorted_pos, data["pos"]), n - 1)
    site = order[j]
    keep = np.isfinite(post) & (sorted_pos[j] == data["pos"])
    native = data["is_native"][data["row"]].astype(bool)
    call = p_site[site] * post

    def per_site(mask: NDArray[np.bool_], weights: Optional[NDArray[np.float64]] = None) -> NDArray[np.float64]:
        w = None if weights is None else weights[mask]
        return np.bincount(site[mask], weights=w, minlength=n).astype(np.float64)

    nat, ctl = keep & native, keep & ~native
    n_nat, n_ctl = per_site(nat), per_site(ctl)
    n_mod = per_site(nat & (call > mod_threshold))
    has = n_nat > 0
    out["mod_ratio"][has] = n_mod[has] / n_nat[has]
    # Beta posterior on the binary calls, as in the DTW / HMM aggregation
    out["ci_low"][has] = beta_dist.ppf(0.025, 1.0 + n_mod[has], 1.0 + n_nat[has] - n_mod[has])
    out["ci_high"][has] = beta_dist.ppf(0.975, 1.0 + n_mod[has], 1.0 + n_nat[has] - n_mod[has])
    out["mean_p_mod"][has] = per_site(nat, call)[has] / n_nat[has]
    both = has & (n_ctl > 0)
    out["effect_size"][both] = out["mean_p_mod"][both] - per_site(ctl, call)[both] / n_ctl[both]
    return out


def finalise_run(
    raw_paths: Sequence[tuple[str, Path, Path]],
    output_dir: Path,
    *,
    write_bam: bool,
    native_bam: Path,
    ivt_bam: Path,
    bam_header_dict: Optional[dict],
    mod_threshold: float = 0.9,
    threads: int = 1,
) -> tuple[list[tuple[str, Path, Optional[Path]]], int, int]:
    """Calibrate across all contigs and write the final per-contig slices.

    Parameters
    ----------
    raw_paths
        ``(contig, raw_tsv, reads_npz)`` for every completed contig.
    output_dir
        Run output directory (``calibration.json`` is written here; slices
        go next to the raw files).
    mod_threshold
        Read-call threshold of ``mod_ratio`` (as in the DTW / HMM model).

    Returns
    -------
    tuple
        ``([(contig, final_tsv, final_bam_or_None), ...], n_sites, n_significant)``.
    """
    loaded = []
    for contig, raw, reads in sorted(raw_paths, key=lambda t: t[0]):
        site_rows, cols = _read_raw(raw)
        loaded.append((contig, raw, reads, site_rows, cols))

    def cat(name: str) -> np.ndarray:
        parts = [c[name] for *_rest, c in loaded]
        return np.concatenate(parts) if parts else np.zeros(0)

    llr, mp_, zf, zd, ze = (cat(n) for n in ("llr_sm", "meanpost_diff", "z_feat", "z_dtw", "z_err"))
    depth = {"n_native": cat("n_sm_native"), "n_ivt": cat("n_sm_ivt")}
    cal = fit_calibration(llr, mp_, zf, zd, ze, **depth)
    out = apply_calibration(cal, llr, mp_, zf, zd, ze, **depth)
    with (Path(output_dir) / CALIBRATION_FILENAME).open("w") as fh:
        json.dump({"model_version": MODEL_VERSION, **cal.to_dict()}, fh, indent=1)
    logger.info(
        "Integrated model calibration: %s over %d sites, %d with a mixture fit (combined null %.3f±%.3f)",
        cal.mode, cal.n_sites, cal.n_fitted, *cal.combined_null,
    )

    results: list[tuple[str, Path, Optional[Path]]] = []
    bam_jobs = []
    offset = 0
    n_sig = 0
    for contig, raw, reads, site_rows, cols in loaded:
        n = len(site_rows)
        sl = slice(offset, offset + n)
        offset += n
        p_site = out["p_site"][sl]
        pvalue, padj = out["pvalue"][sl], out["padj"][sl]
        calls = read_call_summaries(reads, cols["position"], p_site, mod_threshold)
        stoichiometry = p_site * cols["pi_sm"]
        final = raw.with_name(raw.name[: -len(RAW_SUFFIX)] + ".tsv")
        tmp = final.with_suffix(final.suffix + ".tmp")
        with tmp.open("w", newline="") as fh:
            writer = csv.writer(fh, delimiter="\t")
            for i in range(n):
                contig_name, position, kmer, n_native, n_ivt = site_rows[i]
                writer.writerow([
                    contig_name, position, kmer,
                    _fmt(calls["mod_ratio"][i], ".6f"),
                    _fmt(calls["ci_low"][i], ".6f"),
                    _fmt(calls["ci_high"][i], ".6f"),
                    f"{pvalue[i]:.6e}",
                    f"{padj[i]:.6e}",
                    _fmt(calls["effect_size"][i], ".6f"),
                    n_native, n_ivt,
                    _fmt(calls["mean_p_mod"][i], ".6f"),
                    _fmt(stoichiometry[i], ".6f"),
                    _fmt(cols["pi_sm"][i], ".6f"),
                    _fmt(cols["llr_sm"][i], ".6g"),
                    _fmt(p_site[i], ".6f"),
                    _fmt(out["z_meanpost"][sl][i], ".6f"),
                    _fmt(cols["z_feat"][i], ".6f"),
                    _fmt(cols["z_dtw"][i], ".6f"),
                    _fmt(cols["z_err"][i], ".6f"),
                    _fmt(out["z_combined"][sl][i], ".6f"),
                    str(int(cols["n_sm_native"][i])),
                    str(int(cols["n_sm_ivt"][i])),
                ])
        os.replace(tmp, final)
        n_sig += int((padj < 0.05).sum())
        bam_path: Optional[Path] = None
        if write_bam and bam_header_dict is not None:
            bam_path = raw.with_name(raw.name[: -len(RAW_SUFFIX)] + ".bam")
            p_by_pos = {int(p): float(v) for p, v in zip(cols["position"], p_site)}
            bam_jobs.append((contig, reads, p_by_pos, native_bam, ivt_bam, bam_header_dict, bam_path))
        results.append((contig, final, bam_path))

    if bam_jobs:
        if threads > 1 and len(bam_jobs) > 1:
            with ProcessPoolExecutor(max_workers=threads, mp_context=mp.get_context("spawn")) as ex:
                list(ex.map(_write_contig_bam, *zip(*bam_jobs)))
        else:
            for job in bam_jobs:
                _write_contig_bam(*job)
    return results, offset, n_sig


def _write_contig_bam(
    contig: str,
    reads_npz: Path,
    p_site_by_pos: dict[int, float],
    native_bam: Path,
    ivt_bam: Path,
    header_dict: dict,
    out_path: Path,
) -> Path:
    import pysam

    from baleen.eventalign._read_bam import flush_read_calls_to_bam

    data = np.load(reads_npz, allow_pickle=True)
    names = data["read_names"]
    is_native = data["is_native"]
    read_positions: dict[str, list[tuple[str, int, float, bool]]] = defaultdict(list)
    for row, pos, post in zip(data["row"], data["pos"], data["post"]):
        gate = p_site_by_pos.get(int(pos))
        if gate is None or not np.isfinite(post):
            continue
        read_positions[str(names[row])].append((contig, int(pos), float(gate * post), bool(is_native[row])))
    header = pysam.AlignmentHeader.from_dict(header_dict)
    return flush_read_calls_to_bam(contig, read_positions, native_bam, ivt_bam, header, out_path)


def completed_raw(per_contig_dir: Path, safe_name: str) -> Optional[tuple[Path, Path]]:
    """Raw files of a finished contig, or ``None`` if it must be (re)computed."""
    raw = per_contig_dir / f"{safe_name}{RAW_SUFFIX}"
    reads = per_contig_dir / f"{safe_name}{READS_SUFFIX}"
    if not raw.exists() or not reads.exists():
        return None
    return raw, reads


def count_raw_sites(raw: Path) -> int:
    with raw.open() as fh:
        return max(sum(1 for line in fh if line.strip()) - 1, 0)
