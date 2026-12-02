from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
import logging
import multiprocessing as mp
import os
import pickle
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import TYPE_CHECKING, Any, Literal, Optional, Protocol, TypedDict, Union, cast

import numpy as np
from numpy.typing import NDArray
from tqdm.auto import tqdm

from baleen import _dtw
from baleen.eventalign import _bam
from baleen.eventalign import _f5c
from baleen.eventalign import _signal

if TYPE_CHECKING:
    from baleen.eventalign._features import ReadFeatureTable

logger = logging.getLogger(__name__)


def _cgroup_cpu_quota(proc_cgroup: str, cgroup_root: str) -> Optional[float]:
    """Smallest CPU quota (in CPUs) on this process's cgroup path, or ``None``.

    Reads the process's cgroup from ``proc_cgroup`` and walks from it up to
    the hierarchy root, so quotas set on a parent (systemd slices, a container
    sharing the host cgroup namespace) are honoured too.  Supports cgroup v2
    (``cpu.max``) and v1 (``cpu.cfs_quota_us`` / ``cpu.cfs_period_us``).
    """
    root = Path(cgroup_root)
    try:
        lines = Path(proc_cgroup).read_text().splitlines()
    except OSError:
        lines = []
    candidates: list[tuple[str, Path]] = []  # (kind, controller dir for the process)
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        _hier, controllers, rel = parts
        rel = rel.lstrip("/")
        if controllers == "":
            candidates.append(("v2", root / rel))
        elif "cpu" in controllers.split(","):
            for mount in (controllers, "cpu", "cpu,cpuacct", "cpuacct,cpu"):
                if (root / mount).is_dir():
                    candidates.append(("v1", root / mount / rel))
                    break
    if not candidates:  # no /proc info: look at the mount root only
        candidates = [("v2", root), ("v1", root / "cpu")]

    best: Optional[float] = None
    for kind, leaf in candidates:
        d = leaf
        while True:
            q: Optional[float] = None
            try:
                if kind == "v2":
                    quota, period = (d / "cpu.max").read_text().split()[:2]
                    if quota != "max":
                        q = int(quota) / int(period)
                else:
                    quota_us = int((d / "cpu.cfs_quota_us").read_text())
                    period_us = int((d / "cpu.cfs_period_us").read_text())
                    if quota_us > 0 and period_us > 0:
                        q = quota_us / period_us
            except (OSError, ValueError):
                pass
            if q is not None:
                best = q if best is None else min(best, q)
            if d == root or root not in d.parents:
                break
            d = d.parent
    return best


def _available_cpus(
    proc_cgroup: str = "/proc/self/cgroup",
    cgroup_root: str = "/sys/fs/cgroup",
) -> int:
    """CPUs this process may use: the affinity mask (SLURM, taskset, cpusets),
    further limited by any cgroup CPU quota on its cgroup path (e.g.
    ``docker run --cpus``), which the affinity mask does not reflect."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:  # not available on every platform
        n = os.cpu_count() or 1
    quota = _cgroup_cpu_quota(proc_cgroup, cgroup_root)
    if quota is not None:
        n = min(n, max(1, int(quota)))
    return max(1, n)


class ContigFailuresError(RuntimeError):
    """Some contigs could not be processed.

    The run finished for the others and its outputs were written, but they
    are **partial**.  ``failed`` lists the contigs, ``output_paths`` and
    ``metadata`` are what the function would have returned (``results`` for
    :func:`run_pipeline`).  The per-contig files of the successful contigs
    are kept, so the same call with ``resume=True`` only recomputes the
    failed ones.
    """

    def __init__(self, failed: list[str], message: str, *, output_paths: Any = None,
                 metadata: Any = None, results: Any = None) -> None:
        super().__init__(message)
        self.failed = list(failed)
        self.output_paths = output_paths
        self.metadata = metadata
        self.results = results


FAILED_CONTIGS_FILENAME = "failed_contigs.txt"
# A GPU DTW call that fails is retried, then on halves of its positions down
# to this depth (a call that did not fit the device memory then succeeds in
# parts).
_MAX_DTW_SPLIT_DEPTH = 3
# How often the worker pool is rebuilt after a worker process died.
_MAX_POOL_RESTARTS = 5
_EXIT_GPU_UNUSABLE = 70
_RUNNING_DIRNAME = ".running"
# GPU DTW calls of this process that failed and were retried (per process;
# a worker reports the count of each contig in its ContigSummary).
_dtw_recoveries = 0


class GpuUnusableError(RuntimeError):
    """GPU DTW keeps failing in this process, even for a trivial input.

    A CUDA context can be left unusable by an error (and there is no way to
    reset it from here); only a new process gets a new context.  A pool
    worker that raises this is terminated so that the pool is rebuilt.
    """


def _gpu_dtw_works(cuda_device: int) -> bool:
    """Run a trivial DTW on the GPU: is the device still usable from this process?"""
    probe = [[np.array([1.0, 2.0, 3.0], dtype=np.float32), np.array([1.0, 2.5], dtype=np.float32)]]
    try:
        _dtw.dtw_multi_position_pairwise(probe, use_cuda=True, num_streams=1, device_id=cuda_device)
    except Exception:
        return False
    return True


def _dtw_with_retry(
    signal_lists: list[list[NDArray[np.float32]]],
    *,
    use_cuda: Optional[bool],
    num_cuda_streams: int,
    cuda_device: int,
    num_threads: int = 0,
    _depth: int = 0,
) -> list[NDArray[np.float64]]:
    """Multi-position pairwise DTW that survives a GPU error.

    A ``RuntimeError`` from the GPU backend is retried once; if that fails
    too, the positions are split in two halves which are tried separately
    (up to ``_MAX_DTW_SPLIT_DEPTH`` times), which resolves a call that did
    not fit the device memory.  Nothing is moved to the CPU, which would
    be hundreds of times slower and hide the failure.  If the call cannot be
    completed and even a trivial GPU call fails, :class:`GpuUnusableError`
    is raised instead of the original error.  Errors of the CPU backend and
    invalid input are not retried.
    """
    def call() -> list[NDArray[np.float64]]:
        return _dtw.dtw_multi_position_pairwise(
            signal_lists, use_cuda=use_cuda, num_streams=num_cuda_streams, device_id=cuda_device,
            num_threads=num_threads,
        )

    on_gpu = use_cuda is True or (use_cuda is None and _dtw.is_available())
    global _dtw_recoveries
    try:
        return call()
    except RuntimeError as exc:
        if not on_gpu:
            raise
        if _depth == 0:
            _dtw_recoveries += 1
        logger.warning("    GPU DTW failed on %d position(s) (%s); retrying", len(signal_lists), exc)
    try:
        return call()
    except RuntimeError as exc:
        if len(signal_lists) < 2 or _depth >= _MAX_DTW_SPLIT_DEPTH:
            if not _gpu_dtw_works(cuda_device):
                raise GpuUnusableError(
                    f"GPU DTW fails in this process even for a trivial input (last error: {exc})"
                ) from exc
            raise
    mid = len(signal_lists) // 2
    logger.warning("    retry failed; splitting into %d + %d positions", mid, len(signal_lists) - mid)
    kwargs: dict[str, Any] = dict(use_cuda=use_cuda, num_cuda_streams=num_cuda_streams, cuda_device=cuda_device,
                                  num_threads=num_threads, _depth=_depth + 1)
    return _dtw_with_retry(signal_lists[:mid], **kwargs) + _dtw_with_retry(signal_lists[mid:], **kwargs)


def _running_marker(per_contig_dir: Path, contig: str) -> Path:
    return Path(per_contig_dir) / _RUNNING_DIRNAME / f"{_sanitize_contig_filename(contig)}.started"


def _run_contig_worker(**kwargs: Any) -> "ContigSummary":
    """Pool entry point for one contig.

    Leaves a marker file while the contig is being processed, so that the
    parent can tell which contigs were in progress if a worker process dies
    (a segfault or an out-of-memory kill takes no Python exception path).
    """
    marker = _running_marker(kwargs["per_contig_dir"], kwargs["contig"])
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()

    def done() -> None:
        try:
            marker.unlink()
        except OSError:
            pass

    try:
        summary = _process_contig_counting_recoveries(**kwargs)
    except GpuUnusableError as exc:
        # Only a new process gets a new CUDA context.  Dying here, with the
        # marker left in place, makes the parent rebuild the pool and run
        # this contig again in a fresh process.
        sys.stderr.write(f"baleen worker: {exc}; ending this worker process (contig {kwargs['contig']})\n")
        sys.stderr.flush()
        os._exit(_EXIT_GPU_UNUSABLE)
    except BaseException:
        done()
        raise
    done()
    return summary


def _process_contig_counting_recoveries(**kwargs: Any) -> "ContigSummary":
    """:func:`_process_contig_streaming`, recording in the summary how many GPU
    DTW calls of this contig failed and were recovered by a retry."""
    before = _dtw_recoveries
    summary = _process_contig_streaming(**kwargs)
    summary.dtw_recoveries = _dtw_recoveries - before
    return summary


def _write_failed_contigs(output_dir: Path, failed: list[str]) -> Path:
    """Write (or, without failures, remove) ``failed_contigs.txt``."""
    path = Path(output_dir) / FAILED_CONTIGS_FILENAME
    if failed:
        path.write_text("".join(f"{c}\n" for c in sorted(set(failed))))
    elif path.exists():
        path.unlink()
    return path


def _fmt_elapsed(seconds: float) -> str:
    """Format elapsed seconds into a human-readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, secs = divmod(seconds, 60)
    return f"{int(minutes)}m{secs:.1f}s"


def _sanitize_contig_filename(name: str) -> str:
    """Map an arbitrary contig name to a safe filesystem stem.

    SAM spec permits characters like ``/``, ``\\``, ``..`` in reference names.
    To avoid path traversal or collisions when writing per-contig artifacts,
    we replace anything outside ``[A-Za-z0-9._-]`` with ``_`` and append a
    short hash of the original name as a disambiguator.
    """
    import hashlib
    import re

    safe = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    if safe != name:
        digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:8]
        safe = f"{safe}-{digest}"
    return safe


# ---- Resume fingerprint ----------------------------------------------------
# A small JSON file under ``per_contig_dir`` records the inputs + parameters
# of the run that produced the existing per-contig slices.  ``--resume``
# refuses to proceed unless every fingerprint field matches the current run,
# so a half-finished run can never be silently mixed with outputs from a run
# using different ``--min-depth``, modified BAMs, etc.

_RESUME_PARAMS_FILENAME = ".run_params.json"
_RESUME_FINGERPRINT_SCHEMA = 3


def _file_fingerprint(path: Optional[PathLike]) -> Optional[dict]:
    """Cheap (size, mtime_ns) fingerprint — much faster than hashing GBs."""
    if path is None:
        return None
    try:
        st = os.stat(str(path))
    except OSError:
        return None
    return {
        "path": str(Path(path).resolve()),
        "size": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns),
    }


def _compute_resume_fingerprint(
    *,
    native_bam: PathLike,
    native_fastq: PathLike,
    native_blow5: PathLike,
    ivt_bam: PathLike,
    ivt_fastq: PathLike,
    ivt_blow5: PathLike,
    ref_fasta: PathLike,
    min_depth: float,
    depth_mode: str,
    padding: int,
    min_mapq: int,
    primary_only: bool,
    subsample: bool,
    subsample_n: int,
    legacy_scoring: bool,
    mod_threshold: float,
    write_bam: bool,
    run_hmm: bool,
    target_contigs: Optional[list[str]],
    read_intersection: bool,
    signal_backend: str = "f5c",
    chemistry: Optional[str] = None,
    backend_version: Optional[str] = None,
    read_model: str = "dtw-hmm",
    dtw_version: Optional[str] = None,
) -> dict:
    """Build a JSON-serializable dict capturing everything that would
    invalidate a partial run.
    """
    return {
        "schema_version": _RESUME_FINGERPRINT_SCHEMA,
        "inputs": {
            "native_bam": _file_fingerprint(native_bam),
            "native_fastq": _file_fingerprint(native_fastq),
            "native_blow5": _file_fingerprint(native_blow5),
            "ivt_bam": _file_fingerprint(ivt_bam),
            "ivt_fastq": _file_fingerprint(ivt_fastq),
            "ivt_blow5": _file_fingerprint(ivt_blow5),
            "ref_fasta": _file_fingerprint(ref_fasta),
        },
        "params": {
            "min_depth": float(min_depth),
            "depth_mode": str(depth_mode),
            "padding": int(padding),
            "min_mapq": int(min_mapq),
            "primary_only": bool(primary_only),
            "subsample": bool(subsample),
            "subsample_n": int(subsample_n),
            "legacy_scoring": bool(legacy_scoring),
            "mod_threshold": float(mod_threshold),
            "write_bam": bool(write_bam),
            "run_hmm": bool(run_hmm),
            "target_contigs": (
                sorted(target_contigs) if target_contigs else None
            ),
            "read_intersection": bool(read_intersection),
            "signal_backend": str(signal_backend),
            "chemistry": chemistry,
            "backend_version": backend_version,
            "dtw_version": dtw_version,
            "read_model": str(read_model),
            "scoring_version": _integrated_versions()[0] if read_model == "integrated" else None,
            "raw_format_version": _integrated_versions()[1] if read_model == "integrated" else None,
        },
    }


def _integrated_versions() -> tuple[int, int]:
    """Scoring version and raw per-contig file layout of the integrated read model."""
    from baleen.eventalign._integrated import RAW_FORMAT_VERSION, SCORING_VERSION

    return SCORING_VERSION, RAW_FORMAT_VERSION


# Fingerprints written before the scoring version existed stored the model
# version instead; these model versions scored contigs exactly like scoring
# version 1 (they differ only in the run-level calibration).
_LEGACY_MODEL_SCORING = {"sm-2": 1, "sm-3": 1}


def _upgrade_legacy_fingerprint(prior: dict) -> dict:
    """Map a stored ``model_version`` to the ``scoring_version`` it implies."""
    params = dict(prior.get("params") or {})
    if "model_version" in params and "scoring_version" not in params:
        legacy = params.pop("model_version")
        params["scoring_version"] = _LEGACY_MODEL_SCORING.get(legacy, f"model {legacy}") if legacy else None
        prior = {**prior, "params": params}
    return prior


def _validate_resume_compatibility(
    per_contig_dir: Path,
    current: dict,
) -> None:
    """Compare ``current`` against the fingerprint stored under
    ``per_contig_dir`` and raise on any mismatch.
    """
    import json as _json

    fp_path = per_contig_dir / _RESUME_PARAMS_FILENAME
    if not fp_path.exists():
        raise RuntimeError(
            f"Cannot resume: {fp_path} not found.  The directory "
            f"{per_contig_dir} exists but lacks the parameter "
            f"fingerprint required to verify compatibility.  "
            f"Delete {per_contig_dir} or run without --resume."
        )
    try:
        prior = _upgrade_legacy_fingerprint(_json.loads(fp_path.read_text()))
    except (OSError, _json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Cannot resume: failed to read {fp_path}: {exc}"
        ) from exc

    mismatches: list[str] = []
    if prior.get("schema_version") != current.get("schema_version"):
        mismatches.append(
            f"  schema_version: prior={prior.get('schema_version')!r} "
            f"now={current.get('schema_version')!r}"
        )
    for section in ("inputs", "params"):
        prior_section = prior.get(section, {}) or {}
        curr_section = current.get(section, {}) or {}
        for key in sorted(set(prior_section) | set(curr_section)):
            v_prev = prior_section.get(key)
            v_now = curr_section.get(key)
            if v_prev != v_now:
                mismatches.append(
                    f"  {section}.{key}: prior={v_prev!r} now={v_now!r}"
                )
    if mismatches:
        raise RuntimeError(
            "Cannot resume: parameter fingerprint mismatch.  "
            "Resuming would silently mix outputs from different runs.\n"
            + "\n".join(mismatches)
            + f"\nDelete {per_contig_dir} or run without --resume."
        )


def _scan_completed_contigs(
    per_contig_dir: Path,
    passed_contigs: list[str],
    write_bam: bool,
) -> dict[str, "ContigSummary"]:
    """Return contig→ContigSummary for contigs whose per-contig artifacts
    already exist under ``per_contig_dir``.

    A contig is "completed" iff its ``<safe_name>.tsv`` (and, when
    ``write_bam=True``, ``<safe_name>.bam``) is present.  Atomic
    rename in the worker guarantees these files are fully written.
    Counts are recovered by parsing the TSV.  Per-contig slices are
    written without a header (``merge_contig_tsvs`` adds it), so columns
    are located by their position in ``_TSV_COLUMNS``; a header row, if
    present, is skipped.
    """
    import csv as _csv

    from baleen.eventalign._aggregation import _TSV_COLUMNS

    padj_col = _TSV_COLUMNS.index("padj")
    completed: dict[str, ContigSummary] = {}
    for contig in passed_contigs:
        safe = _sanitize_contig_filename(contig)
        tsv = per_contig_dir / f"{safe}.tsv"
        if not tsv.exists():
            continue
        bam = per_contig_dir / f"{safe}.bam"
        if write_bam and not bam.exists():
            continue

        n_sites = 0
        n_significant = 0
        try:
            with tsv.open(newline="") as fh:
                reader = _csv.reader(fh, delimiter="\t")
                for row in reader:
                    # Compare the whole row: a contig may itself be named "contig".
                    if not row or row == _TSV_COLUMNS:
                        continue
                    n_sites += 1
                    if len(row) <= padj_col:
                        continue
                    try:
                        if float(row[padj_col]) < 0.05:
                            n_significant += 1
                    except ValueError:
                        pass
        except OSError:
            # Treat unreadable slice as "not done"; worker will redo it.
            continue

        completed[contig] = ContigSummary(
            contig_name=contig,
            n_sites=n_sites,
            n_positions=0,  # Not recoverable from TSV; only used for logging.
            n_significant=n_significant,
            tsv_path=tsv,
            bam_path=bam if write_bam else None,
        )
    return completed


def _scan_completed_raw(
    per_contig_dir: Path,
    passed_contigs: list[str],
) -> dict[str, "ContigSummary"]:
    """Like :func:`_scan_completed_contigs` for the integrated read model,
    whose per-contig unit is the raw TSV (+ per-read file)."""
    from baleen.eventalign._integrated import completed_raw, count_raw_sites

    out: dict[str, ContigSummary] = {}
    for contig in passed_contigs:
        found = completed_raw(per_contig_dir, _sanitize_contig_filename(contig))
        if found is None:
            continue
        raw, reads = found
        out[contig] = ContigSummary(
            contig_name=contig, n_sites=count_raw_sites(raw), n_positions=0,
            n_significant=0, tsv_path=raw, bam_path=None, reads_path=reads,
        )
    return out


def _write_resume_fingerprint(per_contig_dir: Path, current: dict) -> None:
    """Persist the fingerprint atomically (tmp + rename)."""
    import json as _json

    fp_path = per_contig_dir / _RESUME_PARAMS_FILENAME
    tmp = fp_path.with_suffix(fp_path.suffix + ".tmp")
    tmp.write_text(_json.dumps(current, indent=2, sort_keys=True))
    os.replace(tmp, fp_path)


PathLike = Union[str, Path]


class _DtwDistanceFn(Protocol):
    def __call__(
        self,
        seq1: NDArray[np.float32] | list[float],
        seq2: NDArray[np.float32] | list[float],
        use_cuda: Optional[bool] = None,
    ) -> float: ...


@dataclass
class PositionResult:
    position: int
    reference_kmer: str
    n_native_reads: int
    n_ivt_reads: int
    native_read_names: list[str]
    ivt_read_names: list[str]
    distance_matrix: NDArray[np.float64]


@dataclass
class ContigResult:
    contig: str
    native_depth: float
    ivt_depth: float
    positions: dict[int, PositionResult]
    # Per-read features for the single-molecule model (None unless requested).
    # A plain class-level default, so pickles written before this field
    # existed load with ``features is None``.
    features: Optional["ReadFeatureTable"] = None


@dataclass
class PipelineMetadata:
    f5c_version: str
    min_depth: int
    use_cuda: Optional[bool]
    padding: int
    n_contigs_total: int
    n_contigs_passed_filter: int
    n_contigs_skipped: int
    filter_results: list[_bam.ContigFilterResult]
    signal_backend: str = "f5c"
    backend_version: str = ""
    chemistry: Optional[str] = None


@dataclass
class ContigSummary:
    """Lightweight per-contig outcome returned by the streaming worker.

    Holds counts and on-disk paths to the per-contig TSV/BAM slices —
    no per-read arrays — so the main process memory stays O(N_contigs).
    """
    contig_name: str
    n_sites: int
    n_positions: int
    n_significant: int
    tsv_path: Path
    bam_path: Optional[Path] = None
    reads_path: Optional[Path] = None
    dtw_recoveries: int = 0
    """GPU DTW calls of this contig that failed and succeeded on retry."""


class _SerializedPayload(TypedDict):
    results: dict[str, ContigResult]
    metadata: PipelineMetadata


_dtw_distance = cast(_DtwDistanceFn, _dtw.dtw_distance)
_dtw_pairwise_varlen = _dtw.dtw_pairwise_varlen


def _compute_pairwise_distances(
    signals: list[NDArray[np.float32]],
    *,
    use_cuda: Optional[bool],
) -> NDArray[np.float64]:
    n = len(signals)
    n_pairs = n * (n - 1) // 2
    signal_lengths = [len(s) for s in signals]
    logger.debug(
        "  Computing %d pairwise DTW distances (%d signals, lengths %d–%d)",
        n_pairs, n, min(signal_lengths), max(signal_lengths),
    )
    t0 = time.perf_counter()

    want_cuda = use_cuda is True or (use_cuda is None and _dtw.is_available())

    if want_cuda:
        matrix = _dtw_pairwise_varlen(
            signals,
            use_cuda=True,
        )
    else:
        matrix = _compute_pairwise_batch(signals)

    elapsed = time.perf_counter() - t0
    logger.debug("  DTW computation done: %d pairs in %s", n_pairs, _fmt_elapsed(elapsed))
    return matrix


def _compute_pairwise_batch(
    signals: list[NDArray[np.float32]],
) -> NDArray[np.float64]:
    """Pairwise DTW on the CPU."""
    n = len(signals)
    if n < 2:
        return np.zeros((n, n), dtype=np.float64)
    return _dtw.dtw_pairwise_varlen(signals, use_cuda=False)


def _compute_pairwise_loop(
    signals: list[NDArray[np.float32]],
    *,
    use_cuda: Optional[bool],
) -> NDArray[np.float64]:
    n = len(signals)
    prepped = [
        np.ascontiguousarray(np.asarray(s, dtype=np.float32))
        for s in signals
    ]
    matrix = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            distance = _dtw_distance(
                prepped[i],
                prepped[j],
                use_cuda=use_cuda,
            )
            matrix[i, j] = distance
            matrix[j, i] = distance
    return matrix



_MIN_GPU_PER_WORKER = 4 * 1024 ** 3  # 4 GB — minimum for efficient DTW chunks


def _gpu_concurrent_workers(
    threads: int,
    gpu_mems: list[int],
    cuda_devices: Optional[list[int]],
) -> tuple[int, list[int]]:
    """Estimate how many workers can run GPU DTW concurrently.

    Returns ``(total_gpu_workers, device_for_worker)`` where
    ``device_for_worker[i]`` is the CUDA device index for worker *i*.

    Workers are distributed across devices proportional to each device's
    memory.  Total *threads* is NOT reduced — extra workers run CPU phases
    (f5c, HMM, aggregation) in parallel and naturally stagger their
    DTW phases.
    """
    if threads <= 1:
        devices = cuda_devices if cuda_devices else [0]
        return 1, [devices[0]]

    want_cuda = cuda_devices is None or len(cuda_devices) > 0
    if not want_cuda:
        return threads, []  # CPU mode: no GPU constraint on chunk sizing

    if not gpu_mems:
        gpu_mems = [8 * 1024 ** 3]

    devices = cuda_devices if cuda_devices else list(range(len(gpu_mems)))

    # Compute workers per device proportional to memory
    total_mem = sum(gpu_mems[d] if d < len(gpu_mems) else gpu_mems[0] for d in devices)
    device_for_worker: list[int] = []
    remaining_workers = threads

    for i, dev in enumerate(devices):
        mem = gpu_mems[dev] if dev < len(gpu_mems) else gpu_mems[0]
        if i == len(devices) - 1:
            n_workers = remaining_workers
        else:
            n_workers = max(1, round(threads * mem / total_mem))
            n_workers = min(n_workers, remaining_workers)
        remaining_workers -= n_workers
        device_for_worker.extend([dev] * n_workers)

    total_gpu_workers = len(device_for_worker)

    if len(devices) > 1:
        from collections import Counter
        dist = Counter(device_for_worker)
        logger.info(
            "  Multi-GPU: %d workers across %d devices %s",
            total_gpu_workers, len(devices),
            {d: dist[d] for d in devices},
        )

    return total_gpu_workers, device_for_worker


def _get_gpu_memory(cuda_devices: Optional[list[int]] = None) -> list[int]:
    """Return total GPU memory in bytes per device.

    Parameters
    ----------
    cuda_devices : list[int] or None
        If given, only return memory for these device indices.
        If None, return memory for all visible devices.

    Returns
    -------
    list[int]
        Memory in bytes per device.  Falls back to ``[8 GB]`` on failure.
    """
    all_mems = _dtw.get_per_device_memory()
    if not all_mems:
        return [8 * 1024 ** 3]
    if cuda_devices is not None:
        return [all_mems[d] for d in cuda_devices if d < len(all_mems)]
    return all_mems


def save_results(
    results: dict[str, ContigResult],
    metadata: PipelineMetadata,
    output_path: PathLike,
) -> Path:
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as handle:
        pickle.dump({"results": results, "metadata": metadata}, handle)
    logger.info("Saved pipeline results to %s", out_path)
    return out_path


def load_results(output_path: PathLike) -> tuple[dict[str, ContigResult], PipelineMetadata]:
    in_path = Path(output_path)
    with in_path.open("rb") as handle:
        payload = cast(_SerializedPayload, pickle.load(handle))
    return payload["results"], payload["metadata"]


def _cleanup_paths(paths: list[Path]) -> None:
    for path in paths:
        if path.exists():
            path.unlink()


def _run_chunked_dtw(
    signal_lists: list[list[NDArray[np.float32]]],
    *,
    use_cuda: Optional[bool],
    num_cuda_streams: int,
    cuda_device: int,
    gpu_memory_bytes: Optional[int],
    num_workers: int,
    num_threads: int = 0,
) -> list[NDArray[np.float64]]:
    """Pairwise DTW for many positions, batched to fit the GPU.

    Positions are greedily packed into chunks whose estimated GPU memory
    stays below 80% of the device memory divided among ``num_workers``
    workers sharing it; each chunk is one multi-position DTW call.

    Parameters
    ----------
    signal_lists : list of list of numpy.ndarray
        ``signal_lists[p][r]`` is the 1-D signal of read ``r`` at position
        ``p`` (native reads first, as everywhere in the pipeline).

    Returns
    -------
    list of numpy.ndarray
        One symmetric ``(n_p, n_p)`` distance matrix per position, in input
        order.
    """
    if not signal_lists:
        return []
    total_gpu = gpu_memory_bytes if gpu_memory_bytes is not None else _get_gpu_memory()
    chunk_mem_limit = int(total_gpu * 0.8 / max(num_workers, 1))

    # Greedy bin-packing by estimated GPU memory
    chunks: list[list[int]] = []
    current_chunk: list[int] = []
    current_estimate = 0
    for i, sigs in enumerate(signal_lists):
        pos_estimate = _dtw.estimate_gpu_memory([sigs])
        if current_chunk and current_estimate + pos_estimate > chunk_mem_limit:
            chunks.append(current_chunk)
            current_chunk = [i]
            current_estimate = pos_estimate
        else:
            current_chunk.append(i)
            current_estimate += pos_estimate
    if current_chunk:
        chunks.append(current_chunk)

    matrices: list[NDArray[np.float64]] = []
    for chunk_indices in chunks:
        matrices.extend(_dtw_with_retry(
            [signal_lists[i] for i in chunk_indices],
            use_cuda=use_cuda,
            num_cuda_streams=num_cuda_streams,
            cuda_device=cuda_device,
            num_threads=num_threads,
        ))
    return matrices


def _krill_contig_signals(
    contig: str,
    conditions: tuple[tuple[Path, Path, Optional[set[str]]], ...],
    ref_fasta: Path,
    *,
    chemistry: str,
    align_threads: int,
    primary_only: bool,
    min_mapq: int,
    max_reads: Optional[int],
) -> tuple[tuple[dict[int, _signal.PositionSignals], ...], tuple[list[Any], ...]]:
    """Per-position signals of one contig for each ``(bam, blow5, allowed_reads)``
    condition, via the krill backend (same read selection as the f5c path).

    Returns the per-condition signals and the selected reads."""
    import pysam

    from baleen.eventalign._krill_backend import extract_contig_signals_krill

    with pysam.FastaFile(str(ref_fasta)) as fasta:
        ref_seq = fasta.fetch(contig)
    out = []
    selected = []
    for bam, blow5, allowed in conditions:
        reads, _ = _bam.select_contig_reads(
            bam, contig,
            primary_only=primary_only, min_mapq=min_mapq,
            max_reads=max_reads, allowed_reads=allowed, _validated=True,
        )
        selected.append(reads)
        out.append(extract_contig_signals_krill(
            reads, contig, ref_seq, blow5,
            chemistry=chemistry, num_thread=align_threads,
        ))
    return tuple(out), tuple(selected)


def _build_read_features(
    contig: str,
    ref_fasta: Path,
    native_by_pos: dict[int, _signal.PositionSignals],
    ivt_by_pos: dict[int, _signal.PositionSignals],
    selected_reads: tuple[list[Any], ...],
    position_data: list[tuple[int, str, list[str], list[str], list[NDArray[np.float32]]]],
    *,
    use_cuda: Optional[bool],
    num_cuda_streams: int,
    cuda_device: int,
    gpu_memory_bytes: Optional[int],
    num_workers: int,
    num_threads: int = 0,
) -> "ReadFeatureTable":
    """Per-read features of one contig (see :mod:`baleen.eventalign._features`)."""
    import pysam

    from baleen.eventalign._features import (
        basecall_observations,
        block_mean,
        distance_to_control,
        signal_features,
    )

    native_reads, ivt_reads = selected_reads
    table = signal_features(
        native_by_pos, ivt_by_pos,
        [r.query_name for r in native_reads], [r.query_name for r in ivt_reads],
    )
    with pysam.FastaFile(str(ref_fasta)) as fasta:
        ref_seq = fasta.fetch(contig)
    basecall_observations(table, native_reads, ref_seq, native=True)
    basecall_observations(table, ivt_reads, ref_seq, native=False)

    # Denoised DTW: the same padded windows as the main pass, on 5-sample
    # block means; only each read's median distance to the controls is kept.
    matrices = _run_chunked_dtw(
        [[block_mean(s, 5) for s in sigs] for (_p, _k, _n, _i, sigs) in position_data],
        use_cuda=use_cuda, num_cuda_streams=num_cuda_streams, cuda_device=cuda_device,
        gpu_memory_bytes=gpu_memory_bytes, num_workers=num_workers, num_threads=num_threads,
    )
    d2c = np.full(table.ev_mean.shape, np.nan, dtype=np.float32)
    for (pos, _kmer, nat_names, ivt_names, _sigs), matrix in zip(position_data, matrices):
        col = table.column(pos)
        if not 0 <= col < table.n_columns:
            continue
        dist = distance_to_control(matrix, len(nat_names))
        keys = [(True, n) for n in nat_names] + [(False, n) for n in ivt_names]
        for key, value in zip(keys, dist):
            row = table.row_of.get(key)
            if row is not None:
                d2c[row, col] = value
    table.d2c_bm5 = d2c
    return table


def _process_contig(
    contig: str,
    contig_idx: int,
    total_contigs: int,
    native_bam: Path,
    native_fastq: Path,
    native_blow5: Path,
    ivt_bam: Path,
    ivt_fastq: Path,
    ivt_blow5: Path,
    ref_fasta: Path,
    native_stats: dict[str, _bam.ContigStats],
    ivt_stats: dict[str, _bam.ContigStats],
    tmp_root: Path,
    use_cuda: Optional[bool],
    padding: int,
    rna: bool,
    kmer_model: Optional[str],
    extra_f5c_args: Optional[list[str]],
    min_mapq: int,
    primary_only: bool,
    cleanup_temp: bool,
    num_cuda_streams: int,
    subsample: bool = True,
    subsample_n: int = 300,
    gpu_memory_bytes: Optional[int] = None,
    num_workers: int = 1,
    show_progress: bool = True,
    cuda_device: int = 0,
    allowed_native_reads_path: Optional[Path] = None,
    allowed_ivt_reads_path: Optional[Path] = None,
    signal_backend: str = "f5c",
    chemistry: Optional[str] = None,
    align_threads: int = 1,
    collect_features: bool = False,
    main_dtw: bool = True,
) -> tuple[str, ContigResult]:
    """Process a single contig: read selection → event alignment → signal extraction → DTW.

    This function is designed to be called in parallel by multiple worker processes.

    Parameters
    ----------
    allowed_native_reads_path, allowed_ivt_reads_path : pathlib.Path or None
        Optional paths to newline-separated UUID files restricting which
        reads from the native / IVT BAM are included.  Used by the
        read-id intersection step in ``run_pipeline_streaming`` to keep
        every stage in sync with the BAM ∩ FASTQ ∩ BLOW5 set.  Worker
        loads these once per call (cheap; a few MB max).

    Parameters
    ----------
    contig : str
        Contig name to process.
    contig_idx : int
        Index of this contig (1-based, for logging).
    total_contigs : int
        Total number of contigs (for logging).
    subsample : bool
        If True, subsample reads per condition per contig.
    subsample_n : int
        Max reads per condition when subsampling.
    gpu_memory_bytes : int or None
        GPU memory available for chunking.  Auto-detected if *None*.
    num_workers : int
        Number of parallel workers sharing the GPU.  Chunk memory limit
        is divided by this to prevent GPU OOM.
    signal_backend : {"f5c", "krill"}
        ``"f5c"`` writes per-contig BAMs and runs ``f5c eventalign``;
        ``"krill"`` aligns in memory (no temporary files; FASTQ unused).
    chemistry : {"rna002", "rna004"} or None
        Pore model; required for the krill backend.
    align_threads : int
        Threads for the krill aligner.
    collect_features : bool
        Also build the per-read :class:`ReadFeatureTable` (signal level,
        block-mean DTW distance to control, base-calling observations) and
        attach it as ``ContigResult.features``.  Costs one extra, cheaper DTW
        pass on 5-sample block means.
    main_dtw : bool
        Compute the raw-sample pairwise distance matrices (the input of the
        DTW / HMM model, and by far the most expensive step).  With ``False``
        every ``PositionResult.distance_matrix`` is empty; the integrated
        read model, which only needs the features, runs this way.
    ... (other params match run_pipeline)

    Returns
    -------
    tuple[str, ContigResult]
        (contig_name, result) tuple for aggregation.
    """
    contig_t0 = time.perf_counter()
    logger.info(
        "  [Contig %d/%d] %s  (native_depth=%.1f, ivt_depth=%.1f)",
        contig_idx, total_contigs, contig,
        native_stats[contig].mean_depth, ivt_stats[contig].mean_depth,
    )

    contig_tmp = tmp_root / _sanitize_contig_filename(contig)
    contig_tmp.mkdir(parents=True, exist_ok=True)

    # Resolve the per-condition read-id intersection (if any).  Lazy load
    # inside the worker so we don't pay the pickling cost across spawn.
    from baleen.eventalign._read_ids import load_read_ids
    allowed_native = load_read_ids(allowed_native_reads_path)
    allowed_ivt = load_read_ids(allowed_ivt_reads_path)

    _max_reads = subsample_n if subsample else None
    selected_reads: Optional[tuple[list[Any], ...]] = None
    native_contig_bam: Optional[Path] = None
    ivt_contig_bam: Optional[Path] = None
    native_tsv = contig_tmp / "native.eventalign.tsv"
    ivt_tsv = contig_tmp / "ivt.eventalign.tsv"
    if signal_backend == "krill":
        if chemistry is None:
            raise ValueError("chemistry is required for the krill signal backend")
        logger.info("    Aligning signals in memory (krill, %s)...", chemistry)
        ea_t0 = time.perf_counter()
        (native_by_pos, ivt_by_pos), selected_reads = _krill_contig_signals(
            contig,
            ((native_bam, native_blow5, allowed_native), (ivt_bam, ivt_blow5, allowed_ivt)),
            ref_fasta,
            chemistry=chemistry,
            align_threads=align_threads,
            primary_only=primary_only,
            min_mapq=min_mapq,
            max_reads=_max_reads,
        )
        logger.info("    Alignment done (%s)", _fmt_elapsed(time.perf_counter() - ea_t0))
    else:
        logger.info("    Splitting BAM → native contig BAM...")
        native_contig_bam = _bam.split_bam_contig(
            native_bam,
            contig,
            contig_tmp / "native",
            primary_only=primary_only,
            min_mapq=min_mapq,
            max_reads=_max_reads,
            allowed_reads=allowed_native,
            _validated=True,
        )
        logger.info("    Splitting BAM → IVT contig BAM...")
        ivt_contig_bam = _bam.split_bam_contig(
            ivt_bam,
            contig,
            contig_tmp / "ivt",
            primary_only=primary_only,
            min_mapq=min_mapq,
            max_reads=_max_reads,
            allowed_reads=allowed_ivt,
            _validated=True,
        )

        logger.info("    Running f5c eventalign (native)...")
        ea_t0 = time.perf_counter()
        _ = _f5c.run_eventalign(
            native_contig_bam,
            ref_fasta,
            native_fastq,
            native_blow5,
            native_tsv,
            rna=rna,
            kmer_model=kmer_model,
            extra_args=extra_f5c_args,
            min_mapq=min_mapq,
        )
        logger.info("    Running f5c eventalign (IVT)...")
        _ = _f5c.run_eventalign(
            ivt_contig_bam,
            ref_fasta,
            ivt_fastq,
            ivt_blow5,
            ivt_tsv,
            rna=rna,
            kmer_model=kmer_model,
            extra_args=extra_f5c_args,
            min_mapq=min_mapq,
        )
        logger.info("    Eventalign done (%s)", _fmt_elapsed(time.perf_counter() - ea_t0))
        logger.info("    Parsing signals...")
        native_by_pos = _signal.group_signals_by_position(native_tsv)
        ivt_by_pos = _signal.group_signals_by_position(ivt_tsv)
    common_positions = _signal.get_common_positions(native_by_pos, ivt_by_pos)
    logger.info("    %d common positions found", len(common_positions))

    position_results: dict[int, PositionResult] = {}
    n_skipped = 0
    dtw_t0 = time.perf_counter()

    # Phase 1: Collect all signals (CPU)
    position_data: list[tuple[int, str, list[str], list[str], list[NDArray[np.float32]]]] = []
    contig_short = contig if len(contig) <= 20 else contig[:17] + "..."
    pbar = tqdm(
        total=len(common_positions),
        desc=f"  {contig_short}",
        unit="pos",
        leave=False,
        disable=not show_progress,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}",
    )
    pbar.set_postfix_str("extracting signals")
    for pos in common_positions:
        native_pos = native_by_pos[pos]
        ivt_pos = ivt_by_pos[pos]

        if padding > 0:
            native_read_names, native_signals = _signal.extract_signals_for_dtw_padded(
                native_by_pos, pos, padding,
            )
            ivt_read_names, ivt_signals = _signal.extract_signals_for_dtw_padded(
                ivt_by_pos, pos, padding,
            )
        else:
            native_read_names, native_signals = _signal.extract_signals_for_dtw(native_pos)
            ivt_read_names, ivt_signals = _signal.extract_signals_for_dtw(ivt_pos)

        if not native_signals or not ivt_signals:
            logger.debug(
                "    Skipping pos=%d: empty signals (native=%d, ivt=%d)",
                pos, len(native_signals), len(ivt_signals),
            )
            n_skipped += 1
            pbar.update(1)
            continue

        all_signals = native_signals + ivt_signals
        kmer = native_pos.reference_kmer
        logger.debug(
            "    [Position %d/%d] pos=%d kmer=%s  %d signals (%d native + %d ivt)",
            len(position_data) + 1, len(common_positions), pos,
            kmer,
            len(all_signals), len(native_signals), len(ivt_signals),
        )
        position_data.append((
            pos, kmer,
            native_read_names, ivt_read_names, all_signals,
        ))
        pbar.update(1)

    # Phase 2: Chunked DTW (split positions into GPU-memory-sized batches)
    if position_data:
        if main_dtw:
            pbar.set_postfix_str(f"DTW {len(position_data)} pos")
            pbar.refresh()
            all_matrices = _run_chunked_dtw(
                [d[4] for d in position_data],
                use_cuda=use_cuda,
                num_cuda_streams=num_cuda_streams,
                cuda_device=cuda_device,
                gpu_memory_bytes=gpu_memory_bytes,
                num_workers=num_workers,
                num_threads=align_threads,
            )
        else:
            all_matrices = [np.zeros((0, 0), dtype=np.float64)] * len(position_data)

        # Phase 3: Package results
        for (pos, kmer, nat_names, ivt_names, _sigs), matrix in zip(position_data, all_matrices):
            position_results[pos] = PositionResult(
                position=pos,
                reference_kmer=kmer,
                n_native_reads=len(nat_names),
                n_ivt_reads=len(ivt_names),
                native_read_names=nat_names,
                ivt_read_names=ivt_names,
                distance_matrix=matrix,
            )

    pbar.set_postfix_str(f"done ({len(position_results)} pos, {n_skipped} skipped)")
    pbar.close()

    dtw_elapsed = _fmt_elapsed(time.perf_counter() - dtw_t0)

    features = None
    if collect_features and position_results:
        if selected_reads is None:  # f5c path: same selection as split_bam_contig
            selected_reads = tuple(
                _bam.select_contig_reads(
                    bam, contig, primary_only=primary_only, min_mapq=min_mapq,
                    max_reads=_max_reads, allowed_reads=allowed, _validated=True,
                )[0]
                for bam, allowed in ((native_bam, allowed_native), (ivt_bam, allowed_ivt))
            )
        features = _build_read_features(
            contig, ref_fasta, native_by_pos, ivt_by_pos, selected_reads, position_data,
            use_cuda=use_cuda, num_cuda_streams=num_cuda_streams, cuda_device=cuda_device,
            gpu_memory_bytes=gpu_memory_bytes, num_workers=num_workers, num_threads=align_threads,
        )

    native_depth = native_stats[contig].mean_depth
    ivt_depth = ivt_stats[contig].mean_depth
    result = ContigResult(
        contig=contig,
        native_depth=native_depth,
        ivt_depth=ivt_depth,
        positions=position_results,
        features=features,
    )
    contig_elapsed = _fmt_elapsed(time.perf_counter() - contig_t0)
    logger.info(
        "  [Contig %d/%d] %s done: %d positions (%d skipped), DTW in %s, total %s",
        contig_idx, total_contigs, contig,
        len(position_results), n_skipped, dtw_elapsed, contig_elapsed,
    )

    if cleanup_temp:
        files_to_remove = [native_tsv, ivt_tsv]
        for contig_bam in (native_contig_bam, ivt_contig_bam):
            if contig_bam is not None:
                files_to_remove += [contig_bam, Path(f"{contig_bam}.bai"), contig_bam.with_suffix(".bai")]
        _cleanup_paths(files_to_remove)
        for subdir in [contig_tmp / "native", contig_tmp / "ivt", contig_tmp]:
            if subdir.exists():
                shutil.rmtree(subdir, ignore_errors=True)

    return contig, result


def _process_contig_streaming(
    contig: str,
    contig_idx: int,
    total_contigs: int,
    native_bam: Path,
    native_fastq: Path,
    native_blow5: Path,
    ivt_bam: Path,
    ivt_fastq: Path,
    ivt_blow5: Path,
    ref_fasta: Path,
    native_stats: dict[str, _bam.ContigStats],
    ivt_stats: dict[str, _bam.ContigStats],
    tmp_root: Path,
    use_cuda: Optional[bool],
    padding: int,
    rna: bool,
    kmer_model: Optional[str],
    extra_f5c_args: Optional[list[str]],
    min_mapq: int,
    primary_only: bool,
    cleanup_temp: bool,
    num_cuda_streams: int,
    per_contig_dir: Path,
    bam_header_dict: Optional[dict] = None,
    write_bam: bool = True,
    run_hmm: bool = True,
    hmm_params: object = None,
    keep_intermediate: bool = False,
    intermediate_dir: Optional[Path] = None,
    subsample: bool = True,
    subsample_n: int = 300,
    gpu_memory_bytes: Optional[int] = None,
    legacy_scoring: bool = False,
    num_workers: int = 1,
    mod_threshold: float = 0.9,
    show_progress: bool = True,
    cuda_device: int = 0,
    allowed_native_reads_path: Optional[Path] = None,
    allowed_ivt_reads_path: Optional[Path] = None,
    signal_backend: str = "f5c",
    chemistry: Optional[str] = None,
    align_threads: int = 1,
    read_model: str = "dtw-hmm",
) -> ContigSummary:
    """Process a single contig end-to-end and flush its outputs to disk.

    Stages: DTW → HMM → site aggregation → flush per-contig TSV (always)
    and per-contig BAM (when ``write_bam=True``).  The ``cmr`` is dropped
    before return so peak memory is bounded by a single contig's footprint.

    Parameters
    ----------
    per_contig_dir
        Directory under which ``<contig>.tsv`` and ``<contig>.bam`` are written.
    bam_header
        Pre-built ``pysam.AlignmentHeader`` for output BAMs.  May be ``None``
        when ``write_bam=False``.
    write_bam
        Whether to flush a per-contig BAM slice.
    run_hmm
        Whether to run HMM smoothing (V3).
    hmm_params
        Optional trained HMM parameters.
    keep_intermediate
        If True, save the per-contig ``ContigResult`` pickle.
    intermediate_dir
        Directory for intermediate files (used when *keep_intermediate* is True).
    mod_threshold
        Per-read probability threshold for counting a read as modified.

    Returns
    -------
    ContigSummary
        Lightweight summary of counts + on-disk slice paths.  The full
        ``cmr``/``sites`` payload is **not** returned.
    """
    from baleen.eventalign._aggregation import (
        _benjamini_hochberg,
        aggregate_contig,
        write_site_tsv_rows,
    )
    from baleen.eventalign._hierarchical import compute_sequential_modification_probabilities
    from baleen.eventalign._read_bam import flush_contig_to_bam

    # Stage 1: DTW
    contig_name, contig_result = _process_contig(
        contig=contig,
        contig_idx=contig_idx,
        total_contigs=total_contigs,
        native_bam=native_bam,
        native_fastq=native_fastq,
        native_blow5=native_blow5,
        ivt_bam=ivt_bam,
        ivt_fastq=ivt_fastq,
        ivt_blow5=ivt_blow5,
        ref_fasta=ref_fasta,
        native_stats=native_stats,
        ivt_stats=ivt_stats,
        tmp_root=tmp_root,
        use_cuda=use_cuda,
        padding=padding,
        rna=rna,
        kmer_model=kmer_model,
        extra_f5c_args=extra_f5c_args,
        min_mapq=min_mapq,
        primary_only=primary_only,
        cleanup_temp=cleanup_temp,
        num_cuda_streams=num_cuda_streams,
        subsample=subsample,
        subsample_n=subsample_n,
        gpu_memory_bytes=gpu_memory_bytes,
        num_workers=num_workers,
        show_progress=show_progress,
        cuda_device=cuda_device,
        allowed_native_reads_path=allowed_native_reads_path,
        allowed_ivt_reads_path=allowed_ivt_reads_path,
        signal_backend=signal_backend,
        chemistry=chemistry,
        align_threads=align_threads,
        collect_features=(read_model == "integrated"),
        main_dtw=(read_model != "integrated"),
    )

    # Sanitize once — SAM permits unsafe characters (``/``, ``..``, ``\``)
    # in contig names; we use the sanitized stem for every on-disk artifact.
    safe_name = _sanitize_contig_filename(contig_name)

    if read_model == "integrated":
        # The single-molecule model replaces the DTW / HMM stages.  Raw files
        # only: the run-level calibration (finalise_run) writes the final
        # TSV / BAM slices once every contig is done.
        from baleen.eventalign._integrated import write_raw_outputs

        if keep_intermediate and intermediate_dir is not None:
            intermediate_dir.mkdir(parents=True, exist_ok=True)
            pkl_path = intermediate_dir / f"{safe_name}.pkl"
            with pkl_path.open("wb") as fh:
                pickle.dump(contig_result, fh)
            logger.info("  Saved intermediate: %s", pkl_path)
        sm_t0 = time.perf_counter()
        raw_path, reads_path = write_raw_outputs(contig_result, per_contig_dir, safe_name)
        logger.info(
            "  [Contig %s] single-molecule model done (%s)",
            contig_name, _fmt_elapsed(time.perf_counter() - sm_t0),
        )
        n_positions = len(contig_result.positions)
        del contig_result
        return ContigSummary(
            contig_name=contig_name, n_sites=n_positions, n_positions=n_positions,
            n_significant=0, tsv_path=raw_path, bam_path=None, reads_path=reads_path,
        )

    # Stage 2: HMM smoothing
    hmm_t0 = time.perf_counter()
    cmr = compute_sequential_modification_probabilities(
        contig_result, run_hmm=run_hmm, hmm_params=hmm_params,
        legacy_scoring=legacy_scoring,
        show_progress=show_progress,
    )
    hmm_elapsed = time.perf_counter() - hmm_t0
    logger.info("  [Contig %s] HMM done (%s)", contig_name, _fmt_elapsed(hmm_elapsed))

    # Stage 3: Site-level aggregation with per-transcript FDR
    agg_t0 = time.perf_counter()
    sites = aggregate_contig(cmr, mod_threshold=mod_threshold)
    if sites:
        pvalues = np.array([s.pvalue for s in sites], dtype=np.float64)
        padj = _benjamini_hochberg(pvalues)
        for site, adj in zip(sites, padj):
            site.padj = float(adj)
    agg_elapsed = time.perf_counter() - agg_t0
    logger.info(
        "  [Contig %s] Aggregation done: %d sites (%s)",
        contig_name, len(sites), _fmt_elapsed(agg_elapsed),
    )

    # Optionally save intermediate ContigResult
    if keep_intermediate and intermediate_dir is not None:
        intermediate_dir.mkdir(parents=True, exist_ok=True)
        pkl_path = intermediate_dir / f"{safe_name}.pkl"
        with pkl_path.open("wb") as fh:
            pickle.dump(contig_result, fh)
        logger.info("  Saved intermediate: %s", pkl_path)

    # Stage 4: Streaming flush of per-contig outputs
    per_contig_dir.mkdir(parents=True, exist_ok=True)

    tsv_path = per_contig_dir / f"{safe_name}.tsv"
    tsv_tmp = tsv_path.with_suffix(tsv_path.suffix + ".tmp")
    success = False
    try:
        with tsv_tmp.open("w", newline="") as f:
            write_site_tsv_rows(f, sites)
        os.replace(tsv_tmp, tsv_path)
        success = True
    finally:
        if not success:
            tsv_tmp.unlink(missing_ok=True)

    bam_path: Optional[Path] = None
    if write_bam and bam_header_dict is not None:
        import pysam
        bam_header = pysam.AlignmentHeader.from_dict(bam_header_dict)
        bam_path = per_contig_dir / f"{safe_name}.bam"
        flush_contig_to_bam(cmr, native_bam, ivt_bam, bam_header, bam_path)

    n_significant = sum(1 for s in sites if s.padj < 0.05)
    n_positions = len(cmr.position_stats)
    n_sites = len(sites)

    # Drop the heavy payload before returning to the parent process.
    del cmr
    del sites
    del contig_result

    return ContigSummary(
        contig_name=contig_name,
        n_sites=n_sites,
        n_positions=n_positions,
        n_significant=n_significant,
        tsv_path=tsv_path,
        bam_path=bam_path,
    )


def run_pipeline(
    native_bam: PathLike,
    native_fastq: PathLike,
    native_blow5: PathLike,
    ivt_bam: PathLike,
    ivt_fastq: PathLike,
    ivt_blow5: PathLike,
    ref_fasta: PathLike,
    *,
    min_depth: int = 15,
    depth_mode: Literal["mean_coverage", "read_count"] = "read_count",
    use_cuda: Optional[bool] = None,
    cuda_devices: Optional[list[int]] = None,
    padding: int = 1,
    output_dir: Optional[PathLike] = None,
    cleanup_temp: bool = True,
    rna: bool = True,
    kmer_model: Optional[str] = None,
    extra_f5c_args: Optional[list[str]] = None,
    min_mapq: int = 20,
    primary_only: bool = True,
    threads: int = 1,
    num_cuda_streams: int = 16,
    gpu_memory_limit: Optional[int] = None,
    subsample: bool = True,
    subsample_n: int = 300,
) -> tuple[dict[str, ContigResult], PipelineMetadata]:
    pipeline_t0 = time.perf_counter()
    logger.info("=" * 60)
    logger.info("Starting baleen eventalign pipeline")
    logger.info("  native_bam:   %s", native_bam)
    logger.info("  native_fastq: %s", native_fastq)
    logger.info("  native_blow5: %s", native_blow5)
    logger.info("  ivt_bam:      %s", ivt_bam)
    logger.info("  ivt_fastq:    %s", ivt_fastq)
    logger.info("  ivt_blow5:    %s", ivt_blow5)
    logger.info("  ref_fasta:    %s", ref_fasta)
    logger.info("  min_depth=%d  depth_mode=%s  use_cuda=%s  rna=%s  padding=%d  threads=%d",
                min_depth, depth_mode, use_cuda, rna, padding, threads)
    logger.info("  min_mapq=%d  primary_only=%s  cuda_streams=%d",
                min_mapq, primary_only, num_cuda_streams)
    logger.info("  subsample=%s  subsample_n=%d  gpu_memory_limit=%s",
                subsample, subsample_n, gpu_memory_limit)
    logger.info("  cleanup_temp=%s  kmer_model=%s  extra_f5c_args=%s",
                cleanup_temp, kmer_model, extra_f5c_args)
    from baleen._krill import check_krill

    logger.info("  DTW backend:  krill %s, %s", check_krill(), _dtw.backend())
    logger.info("=" * 60)

    # Validate threads parameter
    if threads < 1:
        raise ValueError(f"threads must be >= 1, got {threads}")

    # Resolve cuda_devices from legacy use_cuda if needed
    if cuda_devices is None and use_cuda is not None:
        if use_cuda is True:
            cuda_devices = None  # auto-detect all GPUs
        elif use_cuda is False:
            cuda_devices = []  # CPU mode
    # Derive use_cuda bool for backward compat in internal code
    if cuda_devices is not None:
        use_cuda = len(cuda_devices) > 0 if cuda_devices else False
    # else: use_cuda stays None (auto-detect)

    native_bam = Path(native_bam)
    native_fastq = Path(native_fastq)
    native_blow5 = Path(native_blow5)
    ivt_bam = Path(ivt_bam)
    ivt_fastq = Path(ivt_fastq)
    ivt_blow5 = Path(ivt_blow5)
    ref_fasta = Path(ref_fasta)

    # ---- Step 1: f5c version check ----
    logger.info("[Step 1/6] Checking f5c availability...")
    f5c_version = _f5c.check_f5c()
    logger.info("[Step 1/6] f5c version %s OK", f5c_version)

    # ---- Step 2: Indexing ----
    logger.info("[Step 2/6] Indexing FASTQ and BLOW5 files...")
    step_t0 = time.perf_counter()
    logger.info("  Indexing native FASTQ against BLOW5...")
    _f5c.index_fastq_blow5(native_fastq, native_blow5)
    logger.info("  Indexing IVT FASTQ against BLOW5...")
    _f5c.index_fastq_blow5(ivt_fastq, ivt_blow5)
    logger.info("  Indexing native BLOW5...")
    _f5c.index_blow5(native_blow5)
    logger.info("  Indexing IVT BLOW5...")
    _f5c.index_blow5(ivt_blow5)
    logger.info("[Step 2/6] Indexing complete (%s)", _fmt_elapsed(time.perf_counter() - step_t0))

    # ---- Step 3: BAM validation & contig stats ----
    logger.info("[Step 3/6] Validating BAMs and computing contig statistics...")
    step_t0 = time.perf_counter()
    _bam.validate_bam(native_bam)
    _bam.validate_bam(ivt_bam)

    logger.info("  Computing native BAM contig stats...")
    native_stats = _bam.get_contig_stats(
        native_bam,
        min_mapq=min_mapq,
        primary_only=primary_only,
        _validated=True,
    )
    logger.info("  Computing IVT BAM contig stats...")
    ivt_stats = _bam.get_contig_stats(
        ivt_bam,
        min_mapq=min_mapq,
        primary_only=primary_only,
        _validated=True,
    )
    logger.info("[Step 3/6] BAM stats complete: %d native contigs, %d IVT contigs (%s)",
                len(native_stats), len(ivt_stats), _fmt_elapsed(time.perf_counter() - step_t0))

    # ---- Step 4: Contig filtering ----
    logger.info("[Step 4/6] Filtering contigs (min_depth=%d, depth_mode=%s)...",
                min_depth, depth_mode)
    passed_contigs, filter_results = _bam.filter_contigs(
        native_stats,
        ivt_stats,
        min_depth=float(min_depth),
        depth_mode=depth_mode,
    )
    logger.info("[Step 4/6] %d/%d contigs passed filtering",
                len(passed_contigs), len(filter_results))
    for fr in filter_results:
        if fr.passed:
            logger.debug("  PASS: %s (native_depth=%.1f, ivt_depth=%.1f)",
                         fr.contig,
                         fr.native_stats.mean_depth if fr.native_stats else 0,
                         fr.ivt_stats.mean_depth if fr.ivt_stats else 0)
        else:
            logger.info("  SKIP: %s — %s", fr.contig, fr.reason.value)

    metadata = PipelineMetadata(
        f5c_version=f5c_version,
        min_depth=min_depth,
        use_cuda=use_cuda,
        padding=padding,
        n_contigs_total=len(filter_results),
        n_contigs_passed_filter=len(passed_contigs),
        n_contigs_skipped=len(filter_results) - len(passed_contigs),
        filter_results=filter_results,
    )

    results: dict[str, ContigResult] = {}

    if not passed_contigs:
        logger.warning("[Step 5/6] No contigs passed filtering; returning empty results.")
        if output_dir is not None:
            _ = save_results(results, metadata, Path(output_dir) / "pipeline_results.pkl")
        elapsed = _fmt_elapsed(time.perf_counter() - pipeline_t0)
        logger.info("Pipeline finished (no results) in %s", elapsed)
        return results, metadata

    # ---- Step 5: Per-contig eventalign + signal extraction + DTW ----
    logger.info("[Step 5/6] Processing %d contigs (eventalign → signals → DTW)...",
                len(passed_contigs))
    tmp_root = Path(tempfile.mkdtemp(prefix="baleen-eventalign-"))
    logger.debug("  Temporary directory: %s", tmp_root)

    gpu_mems = _get_gpu_memory(cuda_devices) if gpu_memory_limit is None else [gpu_memory_limit]
    gpu_workers, device_for_worker = _gpu_concurrent_workers(threads, gpu_mems, cuda_devices)

    failed: list[str] = []
    try:
        if threads > 1:
            # Parallel processing with multiprocessing
            logger.info("  Using %d parallel workers (spawn context)", threads)
            # Spawned workers inherit the environment: keep BLAS single-
            # threaded so N workers do not each start one thread per core.
            for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                os.environ.setdefault(var, "1")
            ctx = mp.get_context('spawn')
            with ProcessPoolExecutor(max_workers=threads, mp_context=ctx) as executor:
                futures = {
                    executor.submit(
                        _process_contig,
                        contig=contig,
                        contig_idx=idx,
                        total_contigs=len(passed_contigs),
                        native_bam=native_bam,
                        native_fastq=native_fastq,
                        native_blow5=native_blow5,
                        ivt_bam=ivt_bam,
                        ivt_fastq=ivt_fastq,
                        ivt_blow5=ivt_blow5,
                        ref_fasta=ref_fasta,
                        native_stats=native_stats,
                        ivt_stats=ivt_stats,
                        tmp_root=tmp_root,
                        use_cuda=use_cuda,
                        padding=padding,
                        rna=rna,
                        kmer_model=kmer_model,
                        extra_f5c_args=extra_f5c_args,
                        min_mapq=min_mapq,
                        primary_only=primary_only,
                        cleanup_temp=cleanup_temp,
                        num_cuda_streams=num_cuda_streams,
                        subsample=subsample,
                        subsample_n=subsample_n,
                        gpu_memory_bytes=gpu_mems[0] if gpu_mems else 8 * 1024 ** 3,
                        num_workers=gpu_workers,
                        show_progress=False,
                        cuda_device=device_for_worker[idx - 1] if device_for_worker else 0,
                    ): contig
                    for idx, contig in enumerate(passed_contigs, 1)
                }
                with tqdm(
                    total=len(passed_contigs),
                    desc="Pipeline",
                    unit="contig",
                    bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} contigs [{elapsed}<{remaining}] {postfix}",
                ) as pbar:
                    for future in as_completed(futures):
                        contig = futures[future]
                        try:
                            contig_name, contig_result = future.result()
                        except Exception:
                            logger.exception("Worker failed for contig %s", contig)
                            failed.append(contig)
                            pbar.update(1)
                            continue
                        results[contig_name] = contig_result
                        n_pos = len(contig_result.positions)
                        pbar.set_postfix_str(f"{contig_name} ({n_pos} pos)")
                        pbar.update(1)
                if failed:
                    logger.error("%d contig(s) failed: %s", len(failed), ", ".join(failed))
        else:
            # Sequential processing (original behavior)
            for contig_idx, contig in enumerate(passed_contigs, 1):
                contig_name, contig_result = _process_contig(
                    contig=contig,
                    contig_idx=contig_idx,
                    total_contigs=len(passed_contigs),
                    native_bam=native_bam,
                    native_fastq=native_fastq,
                    native_blow5=native_blow5,
                    ivt_bam=ivt_bam,
                    ivt_fastq=ivt_fastq,
                    ivt_blow5=ivt_blow5,
                    ref_fasta=ref_fasta,
                    native_stats=native_stats,
                    ivt_stats=ivt_stats,
                    tmp_root=tmp_root,
                    use_cuda=use_cuda,
                    padding=padding,
                    rna=rna,
                    kmer_model=kmer_model,
                    extra_f5c_args=extra_f5c_args,
                    min_mapq=min_mapq,
                    primary_only=primary_only,
                    cleanup_temp=cleanup_temp,
                    num_cuda_streams=num_cuda_streams,
                    subsample=subsample,
                    subsample_n=subsample_n,
                    gpu_memory_bytes=gpu_mems[0] if gpu_mems else 8 * 1024 ** 3,
                    cuda_device=device_for_worker[0] if device_for_worker else 0,
                )
                results[contig_name] = contig_result
    finally:
        if cleanup_temp and tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)

    # ---- Step 6: Save results ----
    if output_dir is not None:
        logger.info("[Step 6/6] Saving results to %s ...", output_dir)
        _ = save_results(results, metadata, Path(output_dir) / "pipeline_results.pkl")
    else:
        logger.info("[Step 6/6] No output_dir specified; results returned in memory only")

    total_positions = sum(len(cr.positions) for cr in results.values())
    pipeline_elapsed = _fmt_elapsed(time.perf_counter() - pipeline_t0)
    logger.info("=" * 60)
    logger.info("Pipeline complete: %d contigs, %d positions, %s",
                len(results), total_positions, pipeline_elapsed)
    logger.info("=" * 60)

    if failed:
        raise ContigFailuresError(
            failed,
            f"{len(set(failed))} of {len(passed_contigs)} contig(s) failed: {', '.join(sorted(set(failed)))}; "
            "the results of the other contigs are in the exception's .results",
            metadata=metadata, results=results,
        )
    return results, metadata


def run_pipeline_streaming(
    native_bam: PathLike,
    native_fastq: Optional[PathLike],
    native_blow5: PathLike,
    ivt_bam: PathLike,
    ivt_fastq: Optional[PathLike],
    ivt_blow5: PathLike,
    ref_fasta: PathLike,
    *,
    min_depth: int = 15,
    depth_mode: Literal["mean_coverage", "read_count"] = "read_count",
    use_cuda: Optional[bool] = None,
    cuda_devices: Optional[list[int]] = None,
    padding: int = 1,
    output_dir: Optional[PathLike] = None,
    cleanup_temp: bool = True,
    rna: bool = True,
    kmer_model: Optional[str] = None,
    extra_f5c_args: Optional[list[str]] = None,
    min_mapq: int = 20,
    primary_only: bool = True,
    threads: int = 1,
    num_cuda_streams: int = 16,
    run_hmm: bool = True,
    hmm_params: object = None,
    target_contigs: Optional[list[str]] = None,
    keep_intermediate: bool = False,
    gpu_memory_limit: Optional[int] = None,
    subsample: bool = True,
    subsample_n: int = 300,
    legacy_scoring: bool = False,
    mod_threshold: float = 0.9,
    write_bam: bool = True,
    resume: bool = False,
    read_intersection: bool = True,
    signal_backend: str = "krill",
    chemistry: str = "auto",
    align_threads: Optional[int] = None,
    read_model: str = "auto",
) -> tuple[dict[str, Any], PipelineMetadata]:
    """Memory-efficient streaming pipeline: DTW → HMM → aggregation per contig.

    Each contig is processed end-to-end in a worker, which writes its
    own ``<contig>.tsv`` and ``<contig>.bam`` slices to
    ``<output_dir>/per_contig/`` and drops the heavy ``cmr`` before
    returning.  The main process then merges slices into final outputs.

    Peak memory is bounded by ``O(single_contig + N_workers)`` rather than
    growing with the total number of contigs.

    Parameters
    ----------
    output_dir
        Required.  Final outputs are written to ``<output_dir>/site_results.tsv``
        and (when *write_bam*) ``<output_dir>/read_results.bam``.  If ``None``,
        a temporary directory is used and cleaned up on exit.
    target_contigs
        If given, only process these contig(s).  Contigs not passing depth
        filters are silently skipped.
    keep_intermediate
        Save per-contig ``ContigResult`` pickles under
        ``<output_dir>/intermediate/`` and keep ``<output_dir>/per_contig/``
        on disk after merging.
    write_bam
        Whether to produce a final ``read_results.bam`` (set to False to
        skip mod-BAM construction entirely).
    run_hmm
        Whether to run HMM smoothing (V3).
    hmm_params
        Optional trained HMM parameters.
    signal_backend
        ``"krill"`` (default): in-memory event alignment of each read's
        signal to its own basecalls, projected to the reference through the
        BAM; the FASTQ inputs are not needed and may be ``None``.  ``"f5c"``:
        ``f5c eventalign`` against the reference (needs FASTQs).
    chemistry
        ``"auto"`` (from the BLOW5 sampling rate), ``"rna002"`` or
        ``"rna004"``.
    align_threads
        Threads per worker for the krill aligner.  Default: the CPUs
        available to this process divided by ``threads``.
    read_model
        ``"auto"`` (default): integrated for RNA002, dtw-hmm otherwise.
        ``"integrated"`` (validated for RNA002; experimental on RNA004): the single-molecule model (signal
        level + denoised DTW + base calling) and the calibrated combined site
        test instead of the DTW / HMM stages, which are not run (no
        raw-sample pairwise DTW; ``run_hmm``, ``hmm_params`` and
        ``legacy_scoring`` have no effect).  Read calls in the BAM are
        P(site) x P(read | site) and every column of the site TSV comes from
        this model (more columns are added; see
        :mod:`baleen.eventalign._integrated`).  ``"dtw-hmm"``: the DTW / kNN
        / HMM per-read probabilities and the Fisher site test.

    Returns
    -------
    tuple[dict[str, Any], PipelineMetadata]
        ``(output_paths, metadata)`` where ``output_paths`` is a dict with
        keys ``site_tsv`` (Path), ``read_bam`` (Path or None),
        ``per_contig_dir`` (Path or None), ``n_total_sites`` (int), and
        ``n_significant`` (int).
    """
    pipeline_t0 = time.perf_counter()
    logger.info("=" * 60)
    logger.info("Starting baleen streaming pipeline")
    logger.info("  native_bam:   %s", native_bam)
    logger.info("  native_fastq: %s", native_fastq)
    logger.info("  native_blow5: %s", native_blow5)
    logger.info("  ivt_bam:      %s", ivt_bam)
    logger.info("  ivt_fastq:    %s", ivt_fastq)
    logger.info("  ivt_blow5:    %s", ivt_blow5)
    logger.info("  ref_fasta:    %s", ref_fasta)
    logger.info("  min_depth=%d  depth_mode=%s  use_cuda=%s  rna=%s  padding=%d  threads=%d",
                min_depth, depth_mode, use_cuda, rna, padding, threads)
    logger.info("  min_mapq=%d  primary_only=%s  cuda_streams=%d",
                min_mapq, primary_only, num_cuda_streams)
    logger.info("  subsample=%s  subsample_n=%d  gpu_memory_limit=%s",
                subsample, subsample_n, gpu_memory_limit)
    logger.info("  run_hmm=%s  legacy_scoring=%s  mod_threshold=%.2f",
                run_hmm, legacy_scoring, mod_threshold)
    logger.info("  target_contigs=%s  keep_intermediate=%s  cleanup_temp=%s",
                target_contigs, keep_intermediate, cleanup_temp)
    logger.info("  kmer_model=%s  extra_f5c_args=%s", kmer_model, extra_f5c_args)
    logger.info("=" * 60)

    if threads < 1:
        raise ValueError(f"threads must be >= 1, got {threads}")

    # Resolve cuda_devices from legacy use_cuda if needed
    if cuda_devices is None and use_cuda is not None:
        if use_cuda is True:
            cuda_devices = None  # auto-detect all GPUs
        elif use_cuda is False:
            cuda_devices = []  # CPU mode
    if cuda_devices is not None:
        use_cuda = len(cuda_devices) > 0 if cuda_devices else False

    if signal_backend not in ("krill", "f5c"):
        raise ValueError(f"signal_backend must be 'krill' or 'f5c', got {signal_backend!r}")
    if chemistry not in ("auto", "rna002", "rna004"):
        raise ValueError(f"chemistry must be 'auto', 'rna002' or 'rna004', got {chemistry!r}")
    if read_model not in ("auto", "integrated", "dtw-hmm"):
        raise ValueError(f"read_model must be 'auto', 'integrated' or 'dtw-hmm', got {read_model!r}")
    if signal_backend == "krill":
        if kmer_model is not None:
            raise ValueError("kmer_model is an f5c option; use signal_backend='f5c' to set it")
        if not rna:
            raise ValueError("the krill backend supports direct RNA only (rna=False needs signal_backend='f5c')")
    elif native_fastq is None or ivt_fastq is None:
        raise ValueError("signal_backend='f5c' needs native_fastq and ivt_fastq")

    if signal_backend == "krill" and (native_fastq is not None or ivt_fastq is not None):
        # krill takes sequences from the BAM; a supplied FASTQ must not
        # influence the read set (intersection) or the resume fingerprint.
        logger.info("  FASTQ inputs are not used by the krill backend; ignoring them")
        native_fastq = ivt_fastq = None

    native_bam = Path(native_bam)
    native_fastq = Path(native_fastq) if native_fastq is not None else None
    native_blow5 = Path(native_blow5)
    ivt_bam = Path(ivt_bam)
    ivt_fastq = Path(ivt_fastq) if ivt_fastq is not None else None
    ivt_blow5 = Path(ivt_blow5)
    ref_fasta = Path(ref_fasta)

    if align_threads is None:
        align_threads = max(1, _available_cpus() // max(threads, 1))

    # ---- Step 1: krill (DTW, and the default signal backend) and f5c ----
    from baleen.eventalign._krill_backend import check_krill

    logger.info("[Step 1/5] Checking krill availability...")
    krill_version = check_krill()
    if use_cuda is True and not _dtw.is_available():
        raise RuntimeError(
            "CUDA was requested but GPU DTW is not available: it needs the CUDA build of krill "
            "(krill==<version>+cu122) and a visible GPU.  Use --no-cuda / use_cuda=False for the CPU."
        )
    logger.info(
        "[Step 1/5] krill version %s OK (DTW backend: %s, align_threads=%d)",
        krill_version, "cpu" if use_cuda is False else _dtw.backend(), align_threads,
    )
    f5c_version = ""
    if signal_backend == "f5c":
        logger.info("[Step 1/5] Checking f5c availability...")
        f5c_version = _f5c.check_f5c()
        backend_version = f5c_version
        logger.info("[Step 1/5] f5c version %s OK", f5c_version)
    else:
        backend_version = krill_version

    # ---- Step 2: Indexing ----
    step_t0 = time.perf_counter()
    if signal_backend == "f5c":
        logger.info("[Step 2/5] Indexing FASTQ and BLOW5 files...")
        _f5c.index_fastq_blow5(native_fastq, native_blow5)
        _f5c.index_fastq_blow5(ivt_fastq, ivt_blow5)
        _f5c.index_blow5(native_blow5)
        _f5c.index_blow5(ivt_blow5)
    else:
        # Index once here (workers would otherwise race on the same files);
        # read-only inputs are indexed through symlinks in a staging dir.
        from baleen.eventalign._inputs import ensure_blow5_index, ensure_fasta_index

        logger.info("[Step 2/5] Indexing BLOW5 and reference files...")
        stage_dir = (
            Path(output_dir) / ".baleen_index" if output_dir is not None
            else Path(tempfile.gettempdir()) / "baleen-index"
        )
        native_blow5 = ensure_blow5_index(native_blow5, stage_dir)
        ivt_blow5 = ensure_blow5_index(ivt_blow5, stage_dir)
        ref_fasta = ensure_fasta_index(ref_fasta, stage_dir)
    resolved_chemistry: Optional[str] = None
    if not rna:
        pass  # DNA (f5c only): no direct-RNA chemistry; f5c's own pore options apply
    elif chemistry == "auto":
        from baleen.eventalign._chemistry import detect_chemistry

        resolved_chemistry = detect_chemistry([native_blow5, ivt_blow5])
        logger.info("[Step 2/5] Detected chemistry: %s", resolved_chemistry)
    else:
        resolved_chemistry = chemistry
    chemistry = resolved_chemistry
    if read_model == "auto":
        read_model = "integrated" if chemistry == "rna002" else "dtw-hmm"
    elif read_model == "integrated" and chemistry != "rna002":
        if chemistry != "rna004":
            raise ValueError(
                f"read_model='integrated' needs direct-RNA data (chemistry={chemistry!r}); "
                "use read_model='dtw-hmm'"
            )
        logger.warning(
            "  The integrated read model is validated for RNA002 only; on RNA004 it is experimental"
        )
    logger.info("[Step 2/5] Read model: %s", read_model)
    if read_model == "integrated" and (hmm_params is not None or not run_hmm or legacy_scoring):
        logger.warning(
            "  hmm_params / run_hmm / legacy_scoring have no effect with the integrated "
            "read model; use read_model='dtw-hmm' for the DTW / HMM path"
        )
    pore_given = any(a == "--pore" or a.startswith("--pore=") for a in (extra_f5c_args or []))
    if signal_backend == "f5c" and chemistry == "rna004" and not pore_given:
        # f5c's default pore model is r9 (RNA002 with --rna).
        extra_f5c_args = list(extra_f5c_args or []) + ["--pore", "rna004"]
    logger.info("[Step 2/5] Indexing complete (%s)", _fmt_elapsed(time.perf_counter() - step_t0))

    # ---- Step 2.5: Read-ID intersection (BAM ∩ [FASTQ ∩] BLOW5) ----
    # f5c eventalign silently drops BAM reads whose UUIDs are not in
    # the BLOW5 signal file; computing the intersection up-front keeps
    # contig stats, ``min_depth`` filtering, and subsampling all in
    # sync with the read set that will actually produce signals.
    #
    # The intersection sets are written to disk and passed by path
    # (not by ``set[str]``) across the worker spawn boundary.
    allowed_native_reads_path: Optional[Path] = None
    allowed_ivt_reads_path: Optional[Path] = None
    allowed_native: Optional[set[str]] = None
    allowed_ivt: Optional[set[str]] = None
    if read_intersection:
        from baleen.eventalign._read_ids import (
            compute_condition_intersection,
            write_read_ids,
        )

        logger.info(
            "[Step 2.5/5] Computing read-id intersection (BAM ∩ %sBLOW5)...",
            "FASTQ ∩ " if signal_backend == "f5c" else "",
        )
        step_t0 = time.perf_counter()
        allowed_native = compute_condition_intersection(
            bam=native_bam,
            fastq=native_fastq,
            blow5=native_blow5,
            primary_only=primary_only,
            min_mapq=min_mapq,
            label="native",
        )
        allowed_ivt = compute_condition_intersection(
            bam=ivt_bam,
            fastq=ivt_fastq,
            blow5=ivt_blow5,
            primary_only=primary_only,
            min_mapq=min_mapq,
            label="ivt",
        )
        logger.info(
            "[Step 2.5/5] Intersection complete: native=%d, ivt=%d reads (%s)",
            len(allowed_native), len(allowed_ivt),
            _fmt_elapsed(time.perf_counter() - step_t0),
        )

        # Persist intersection sets to disk so workers can lazy-load via
        # path instead of receiving multi-MB ``set[str]`` payloads across
        # the spawn pickle boundary (2924 contigs × millions of reads
        # would otherwise dominate dispatch cost).
        _intersection_dir = Path(
            tempfile.mkdtemp(prefix="baleen-intersection-")
        )
        allowed_native_reads_path = write_read_ids(
            allowed_native, _intersection_dir / "allowed_native_reads.txt"
        )
        allowed_ivt_reads_path = write_read_ids(
            allowed_ivt, _intersection_dir / "allowed_ivt_reads.txt"
        )

    # ---- Step 3: BAM validation & contig stats ----
    logger.info("[Step 3/5] Validating BAMs and computing contig statistics...")
    step_t0 = time.perf_counter()
    _bam.validate_bam(native_bam)
    _bam.validate_bam(ivt_bam)
    native_stats = _bam.get_contig_stats(
        native_bam, min_mapq=min_mapq, primary_only=primary_only,
        allowed_reads=allowed_native, _validated=True,
    )
    ivt_stats = _bam.get_contig_stats(
        ivt_bam, min_mapq=min_mapq, primary_only=primary_only,
        allowed_reads=allowed_ivt, _validated=True,
    )
    logger.info("[Step 3/5] BAM stats complete: %d native contigs, %d IVT contigs (%s)",
                len(native_stats), len(ivt_stats), _fmt_elapsed(time.perf_counter() - step_t0))

    # ---- Step 4: Contig filtering ----
    logger.info("[Step 4/5] Filtering contigs (min_depth=%d, depth_mode=%s)...",
                min_depth, depth_mode)
    step_t0 = time.perf_counter()
    passed_contigs, filter_results = _bam.filter_contigs(
        native_stats, ivt_stats, min_depth=float(min_depth), depth_mode=depth_mode,
    )

    # Apply target contig filter
    if target_contigs is not None:
        target_set = set(target_contigs)
        skipped_targets = target_set - set(passed_contigs)
        if skipped_targets:
            logger.warning("  Target contigs not passing filters: %s", sorted(skipped_targets))
        passed_contigs = [c for c in passed_contigs if c in target_set]

    logger.info("[Step 4/5] %d contigs to process (%s)",
                len(passed_contigs), _fmt_elapsed(time.perf_counter() - step_t0))

    metadata = PipelineMetadata(
        f5c_version=f5c_version,
        min_depth=min_depth,
        use_cuda=use_cuda,
        padding=padding,
        n_contigs_total=len(filter_results),
        n_contigs_passed_filter=len(passed_contigs),
        n_contigs_skipped=len(filter_results) - len(passed_contigs),
        filter_results=filter_results,
        signal_backend=signal_backend,
        backend_version=backend_version,
        chemistry=chemistry,
    )

    # Resolve output_dir (use a tempdir if not given, cleaned up on exit).
    output_dir_temp: Optional[Path] = None
    if output_dir is None:
        output_dir_temp = Path(tempfile.mkdtemp(prefix="baleen-output-"))
        output_dir_path = output_dir_temp
        logger.warning(
            "  output_dir not specified; using temporary %s (will be removed)",
            output_dir_path,
        )
    else:
        output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    per_contig_dir = output_dir_path / "per_contig"
    # Detect prior state BEFORE we create the directory.  Missing dir or
    # missing fingerprint both mean "no usable prior run" — even with
    # --resume, treat it as a fresh run (nothing to skip, nothing to
    # validate against).  This matters for legacy interrupted runs that
    # pre-date the fingerprint file.
    fp_path_pre = per_contig_dir / _RESUME_PARAMS_FILENAME
    has_prior_fingerprint = per_contig_dir.exists() and fp_path_pre.exists()
    per_contig_dir.mkdir(parents=True, exist_ok=True)

    site_tsv_path = output_dir_path / "site_results.tsv"
    final_bam_path: Optional[Path] = (
        output_dir_path / "read_results.bam" if write_bam else None
    )

    # ---- Resume: scan & validate before dispatching workers ----
    fingerprint = _compute_resume_fingerprint(
        native_bam=native_bam,
        native_fastq=native_fastq,
        native_blow5=native_blow5,
        ivt_bam=ivt_bam,
        ivt_fastq=ivt_fastq,
        ivt_blow5=ivt_blow5,
        ref_fasta=ref_fasta,
        min_depth=min_depth,
        depth_mode=depth_mode,
        padding=padding,
        min_mapq=min_mapq,
        primary_only=primary_only,
        subsample=subsample,
        subsample_n=subsample_n,
        legacy_scoring=legacy_scoring,
        mod_threshold=mod_threshold,
        write_bam=write_bam,
        run_hmm=run_hmm,
        target_contigs=target_contigs,
        read_intersection=read_intersection,
        signal_backend=signal_backend,
        chemistry=chemistry,
        backend_version=backend_version,
        read_model=read_model,
        dtw_version=f"krill {krill_version}",
    )
    resumed_summaries: list[ContigSummary] = []
    if resume:
        if has_prior_fingerprint:
            _validate_resume_compatibility(per_contig_dir, fingerprint)
            if read_model == "integrated":
                resumed_map = _scan_completed_raw(per_contig_dir, passed_contigs)
            else:
                resumed_map = _scan_completed_contigs(
                    per_contig_dir, passed_contigs, write_bam,
                )
            resumed_summaries = list(resumed_map.values())
            if resumed_summaries:
                logger.info(
                    "[Resume] Skipping %d/%d contigs already on disk under %s",
                    len(resumed_summaries), len(passed_contigs), per_contig_dir,
                )
            passed_contigs = [c for c in passed_contigs if c not in resumed_map]
        else:
            logger.info(
                "[Resume] No %s under %s; treating as a fresh run.",
                _RESUME_PARAMS_FILENAME, per_contig_dir,
            )
    _write_resume_fingerprint(per_contig_dir, fingerprint)

    if not passed_contigs and not resumed_summaries:
        logger.warning("[Step 5/5] No contigs to process; returning empty results.")
        # Still write an empty TSV (header only) for consistency, unless we
        # are going to delete the parent tempdir on the way out.
        from baleen.eventalign._aggregation import write_site_tsv
        write_site_tsv([], site_tsv_path)
        # Clean up empty per_contig dir we just created.
        shutil.rmtree(per_contig_dir, ignore_errors=True)
        returned_site_tsv: Optional[Path] = site_tsv_path
        if output_dir_temp is not None:
            shutil.rmtree(output_dir_temp, ignore_errors=True)
            returned_site_tsv = None
        elapsed = _fmt_elapsed(time.perf_counter() - pipeline_t0)
        logger.info("Pipeline finished (no results) in %s", elapsed)
        return (
            {
                "site_tsv": returned_site_tsv,
                "read_bam": None,
                "per_contig_dir": None,
                "n_total_sites": 0,
                "n_significant": 0,
            },
            metadata,
        )

    # ---- Step 5: Per-contig streaming (DTW → HMM → aggregation → flush) ----
    logger.info("[Step 5/5] Processing %d contigs (streaming flush: DTW → HMM → aggregation → disk)...",
                len(passed_contigs))
    step5_t0 = time.perf_counter()
    tmp_root = Path(tempfile.mkdtemp(prefix="baleen-streaming-"))

    intermediate_dir: Optional[Path] = None
    if keep_intermediate:
        intermediate_dir = output_dir_path / "intermediate"

    # Build BAM header once (heavy I/O).  pysam.AlignmentHeader is NOT
    # picklable (cdef-class with non-trivial __cinit__), so we ship its
    # ``to_dict()`` representation across the spawn boundary and rebuild
    # in each worker via ``pysam.AlignmentHeader.from_dict``.
    bam_header_dict: Optional[dict] = None
    if write_bam:
        # Ensure full input BAMs are indexed for per-contig fetch().
        from baleen.eventalign._read_bam import (
            _build_header_from_bam,
            _ensure_bam_indexed,
            merge_contig_bams,
        )
        _ensure_bam_indexed(native_bam)
        _ensure_bam_indexed(ivt_bam)
        bam_header_dict = _build_header_from_bam(native_bam, ref_fasta).to_dict()

    from baleen.eventalign._aggregation import merge_contig_tsvs

    gpu_mems = _get_gpu_memory(cuda_devices) if gpu_memory_limit is None else [gpu_memory_limit]
    gpu_workers, device_for_worker = _gpu_concurrent_workers(threads, gpu_mems, cuda_devices)

    summaries: list[ContigSummary] = list(resumed_summaries)
    failed: list[str] = []
    restarts = 0  # times the worker pool had to be rebuilt

    try:
        worker_kwargs = dict(
            native_bam=native_bam,
            native_fastq=native_fastq,
            native_blow5=native_blow5,
            ivt_bam=ivt_bam,
            ivt_fastq=ivt_fastq,
            ivt_blow5=ivt_blow5,
            ref_fasta=ref_fasta,
            native_stats=native_stats,
            ivt_stats=ivt_stats,
            tmp_root=tmp_root,
            use_cuda=use_cuda,
            padding=padding,
            rna=rna,
            kmer_model=kmer_model,
            extra_f5c_args=extra_f5c_args,
            min_mapq=min_mapq,
            primary_only=primary_only,
            cleanup_temp=cleanup_temp,
            num_cuda_streams=num_cuda_streams,
            per_contig_dir=per_contig_dir,
            bam_header_dict=bam_header_dict,
            write_bam=write_bam,
            run_hmm=run_hmm,
            hmm_params=hmm_params,
            keep_intermediate=keep_intermediate,
            intermediate_dir=intermediate_dir,
            subsample=subsample,
            subsample_n=subsample_n,
            gpu_memory_bytes=gpu_mems[0] if gpu_mems else 8 * 1024 ** 3,
            legacy_scoring=legacy_scoring,
            num_workers=gpu_workers,
            mod_threshold=mod_threshold,
            show_progress=(threads <= 1),
            allowed_native_reads_path=allowed_native_reads_path,
            allowed_ivt_reads_path=allowed_ivt_reads_path,
            signal_backend=signal_backend,
            chemistry=chemistry,
            align_threads=align_threads,
            read_model=read_model,
        )

        if not passed_contigs:
            logger.info("  All contigs already on disk — no workers dispatched.")
        elif threads > 1:
            logger.info("  Using %d parallel workers (spawn context)", threads)
            # Spawned workers inherit the environment: keep BLAS single-
            # threaded so N workers do not each start one thread per core.
            for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                os.environ.setdefault(var, "1")
            ctx = mp.get_context('spawn')
            shutil.rmtree(per_contig_dir / _RUNNING_DIRNAME, ignore_errors=True)  # markers of a killed run
            with tqdm(
                total=len(passed_contigs),
                desc="Pipeline",
                unit="contig",
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} contigs [{elapsed}<{remaining}] {postfix}",
            ) as pbar:

                def run_pool(items: list[tuple[int, str]], n_workers: int) -> list[tuple[int, str]]:
                    """Process ``(index, contig)`` items; return those left unfinished
                    because a worker process died (which breaks the whole pool)."""
                    unfinished: list[tuple[int, str]] = []
                    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as executor:
                        futures: dict[Any, tuple[int, str]] = {}
                        for n_submitted, (idx, contig) in enumerate(items):
                            try:
                                future = executor.submit(
                                    _run_contig_worker,
                                    contig=contig,
                                    contig_idx=idx,
                                    total_contigs=len(passed_contigs),
                                    cuda_device=device_for_worker[(idx - 1) % len(device_for_worker)] if device_for_worker else 0,
                                    **worker_kwargs,
                                )
                            except BrokenProcessPool:
                                # a worker died while contigs were still being submitted
                                unfinished.extend(items[n_submitted:])
                                break
                            futures[future] = (idx, contig)
                        for future in as_completed(futures):
                            idx, contig = futures[future]
                            try:
                                summary = future.result()
                            except BrokenProcessPool:
                                unfinished.append((idx, contig))
                                continue
                            except Exception:
                                logger.exception("Worker failed for contig %s", contig)
                                failed.append(contig)
                                pbar.update(1)
                                continue
                            summaries.append(summary)
                            pbar.set_postfix_str(
                                f"{summary.contig_name} ({summary.n_sites} sites)"
                            )
                            pbar.update(1)
                    return unfinished

                items = list(enumerate(passed_contigs, 1))
                while items:
                    unfinished = run_pool(items, threads)
                    if not unfinished:
                        break
                    # A worker died.  Contigs that were being processed are the
                    # suspects: each is run alone, so one that kills its worker
                    # again is identified and given up; the rest go back to a
                    # full pool.
                    restarts += 1
                    unfinished.sort()  # futures of a broken pool come back in no particular order
                    suspects = [it for it in unfinished if _running_marker(per_contig_dir, it[1]).exists()]
                    rest = [it for it in unfinished if it not in suspects]
                    shutil.rmtree(per_contig_dir / _RUNNING_DIRNAME, ignore_errors=True)
                    logger.warning(
                        "  A worker process died (%d contig(s) unfinished, %d of them in progress); "
                        "restarting the pool (%d/%d)",
                        len(unfinished), len(suspects), restarts, _MAX_POOL_RESTARTS,
                    )
                    if restarts > _MAX_POOL_RESTARTS:
                        logger.error(
                            "  The worker pool broke %d times; giving up on %d contig(s). "
                            "If workers are being killed for memory, lower --threads.",
                            restarts, len(unfinished),
                        )
                        failed.extend(contig for _idx, contig in unfinished)
                        pbar.update(len(unfinished))
                        break
                    for item in suspects:
                        if run_pool([item], 1):
                            logger.error("Contig %s made its worker process die twice; giving up on it", item[1])
                            failed.append(item[1])
                            pbar.update(1)
                            shutil.rmtree(per_contig_dir / _RUNNING_DIRNAME, ignore_errors=True)
                    items = rest
            shutil.rmtree(per_contig_dir / _RUNNING_DIRNAME, ignore_errors=True)
            if failed:
                logger.error("%d contig(s) failed: %s", len(failed), ", ".join(failed))
        else:
            for contig_idx, contig in enumerate(passed_contigs, 1):
                try:
                    summary = _process_contig_counting_recoveries(
                        contig=contig,
                        contig_idx=contig_idx,
                        total_contigs=len(passed_contigs),
                        cuda_device=device_for_worker[0] if device_for_worker else 0,
                        **worker_kwargs,
                    )
                except GpuUnusableError:
                    # No other process to move to: the remaining contigs cannot
                    # be computed in this run either.
                    logger.exception("GPU unusable while processing contig %s; stopping", contig)
                    failed.extend(passed_contigs[contig_idx - 1:])
                    break
                except Exception:
                    logger.exception("Worker failed for contig %s", contig)
                    failed.append(contig)
                    continue
                summaries.append(summary)
            if failed:
                logger.error("%d contig(s) failed: %s", len(failed), ", ".join(failed))
    finally:
        if cleanup_temp and tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)
        # Clean up intersection set files (only present when read_intersection=True).
        if allowed_native_reads_path is not None:
            inter_parent = Path(allowed_native_reads_path).parent
            if inter_parent.name.startswith("baleen-intersection-") and inter_parent.exists():
                shutil.rmtree(inter_parent, ignore_errors=True)

    # ---- Final merge step ----
    sorted_summaries = sorted(summaries, key=lambda s: s.contig_name)

    if read_model == "integrated":
        # Run-level calibration, then the final per-contig slices.
        from baleen.eventalign._integrated import FINAL_COLUMNS, finalise_run

        fin_t0 = time.perf_counter()
        final_slices, _, n_sig_integrated = finalise_run(
            [(s.contig_name, s.tsv_path, s.reads_path) for s in sorted_summaries],
            output_dir_path,
            write_bam=write_bam, native_bam=native_bam, ivt_bam=ivt_bam,
            bam_header_dict=bam_header_dict, mod_threshold=mod_threshold, threads=threads,
        )
        logger.info("  Finalised %d contigs (%s)", len(final_slices),
                    _fmt_elapsed(time.perf_counter() - fin_t0))
        tsv_inputs = [tsv for _c, tsv, _b in final_slices]
        bam_inputs = [bam for _c, _t, bam in final_slices if bam is not None]
        tsv_columns: Optional[list[str]] = FINAL_COLUMNS
    else:
        tsv_inputs = [s.tsv_path for s in sorted_summaries]
        bam_inputs = [s.bam_path for s in sorted_summaries if s.bam_path is not None]
        tsv_columns = None

    merge_contig_tsvs(tsv_inputs, site_tsv_path, columns=tsv_columns)

    if write_bam:
        if bam_inputs:
            merge_contig_bams(bam_inputs, final_bam_path, threads=max(threads, 1))
        else:
            final_bam_path = None

    n_total_sites = sum(s.n_sites for s in sorted_summaries)
    if read_model == "integrated":
        n_significant = n_sig_integrated
    else:
        n_significant = sum(s.n_significant for s in sorted_summaries)
    total_positions = sum(s.n_positions for s in sorted_summaries)

    # With failed contigs the per-contig files stay, so that the same command
    # with resume=True recomputes only those.
    failed_path = _write_failed_contigs(output_dir_path, failed)
    if not keep_intermediate and not failed:
        shutil.rmtree(per_contig_dir, ignore_errors=True)
        per_contig_dir_out: Optional[Path] = None
    else:
        per_contig_dir_out = per_contig_dir

    step5_elapsed = _fmt_elapsed(time.perf_counter() - step5_t0)
    logger.info("[Step 5/5] Streaming complete (%s)", step5_elapsed)
    pipeline_elapsed = _fmt_elapsed(time.perf_counter() - pipeline_t0)
    logger.info("=" * 60)
    logger.info(
        "Streaming pipeline complete: %d contigs, %d positions, %d sites, %s",
        len(sorted_summaries), total_positions, n_total_sites, pipeline_elapsed,
    )
    logger.info("=" * 60)

    # Errors that were recovered leave complete results, but are reported.
    n_recovered = sum(s.dtw_recoveries for s in sorted_summaries)
    if n_recovered or restarts:
        logger.warning(
            "Recovered during this run: %d GPU DTW error(s) retried successfully (in %d contig(s)), "
            "%d restart(s) of the worker pool after a worker process died.%s",
            n_recovered, sum(1 for s in sorted_summaries if s.dtw_recoveries), restarts,
            "" if failed else " The results are complete.",
        )

    output_paths: dict[str, Any] = {
        "site_tsv": site_tsv_path,
        "read_bam": final_bam_path,
        "per_contig_dir": per_contig_dir_out,
        "n_total_sites": n_total_sites,
        "n_significant": n_significant,
        "n_dtw_recoveries": n_recovered,
        "n_pool_restarts": restarts,
    }

    if output_dir_temp is not None:
        # Caller did not pass an output_dir — clean up everything we wrote
        # and null the paths in the returned dict so callers do not chase
        # references to deleted files.  If the caller needs persistence,
        # they should pass output_dir.
        shutil.rmtree(output_dir_temp, ignore_errors=True)
        output_paths["site_tsv"] = None
        output_paths["read_bam"] = None
        output_paths["per_contig_dir"] = None

    if failed:
        n_failed = len(set(failed))
        raise ContigFailuresError(
            failed,
            f"{n_failed} of {n_failed + len(sorted_summaries)} contig(s) failed (listed in {failed_path}); "
            "the outputs written are PARTIAL. Run the same command with --resume / resume=True to "
            "compute only the failed contigs.",
            output_paths=output_paths, metadata=metadata,
        )
    return output_paths, metadata
