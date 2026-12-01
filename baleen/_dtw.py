"""Dynamic Time Warping distances between raw signal segments.

Baleen does not ship a DTW implementation of its own: every distance is
computed by krill (see :mod:`baleen._krill`), which has

- a GPU backend, the cuDTW++ warp-shuffle kernels, in its CUDA wheel
  (``krill==<ver>+cu122``), and
- a multithreaded CPU backend, always present.

Both return the DTW distance of the signals as given (squared-euclidean
local cost, three-neighbour recurrence, final square root; no band, no
normalisation).  One difference: a GPU kernel holds at most 2047 samples per
signal (2046 when the lengths within a position differ), longer signals are
resampled down to that; the CPU computes them at full length.

``use_cuda`` selects the backend everywhere in this module: ``None`` uses the
GPU when krill can (see :func:`is_available`), ``True`` requires it,
``False`` uses the CPU.  A GPU call that fails raises ``RuntimeError``; this
module never falls back to the CPU on its own, since the CPU is hundreds of
times slower and a silent fallback would hide the failure (the pipeline
retries on the GPU, see :mod:`baleen.eventalign._pipeline`).

Public API
----------
- ``dtw_distance``, ``dtw_pairwise``, ``dtw_pairwise_varlen``,
  ``dtw_multi_position_pairwise``
- ``backend()``, ``is_available()``
- ``estimate_gpu_memory``, ``get_device_count``, ``get_per_device_memory``
"""

from __future__ import annotations

import importlib
import logging
import subprocess
from typing import Any, Optional

import numpy as np
from numpy.typing import NDArray

from baleen._krill import check_krill

_log = logging.getLogger(__name__)

# Kernel widths of the GPU backend (only used to estimate device memory).
_MAX_KERNEL_LEN = 2047
_BUCKETS = (127, 255, 511, 1023, 2047)

_krill_module: Any = None


def _krill() -> Any:
    """The krill module, checked once per process (missing or too old: RuntimeError)."""
    global _krill_module
    if _krill_module is None:
        check_krill()
        _krill_module = importlib.import_module("krill")
    return _krill_module


def is_available() -> bool:
    """Whether DTW can run on a GPU right now (CUDA build of krill and a device)."""
    try:
        return bool(_krill().dtw_available())
    except RuntimeError:
        return False


def backend() -> str:
    """Backend used when ``use_cuda`` is left at ``None``: ``"cuda"`` or ``"cpu"``."""
    return "cuda" if is_available() else "cpu"


def _use_gpu(use_cuda: Optional[bool]) -> bool:
    """Resolve ``use_cuda`` to krill's ``use_gpu`` (never ``None``: no silent CPU fallback)."""
    if use_cuda is False:
        return False
    if use_cuda is True:
        if not is_available():
            raise RuntimeError(
                "CUDA DTW requested but not available: it needs the CUDA build of krill "
                "(krill==<version>+cu122) and a visible GPU.  Use use_cuda=False / --no-cuda for the CPU."
            )
        return True
    return is_available()


def _as_signal(s: Any) -> NDArray[np.float32]:
    return np.ascontiguousarray(np.asarray(s, dtype=np.float32))


def dtw_distance(seq1: Any, seq2: Any, use_cuda: Optional[bool] = None) -> float:
    """DTW distance between two 1-D signals."""
    a, b = _as_signal(seq1), _as_signal(seq2)
    if a.ndim != 1:
        raise ValueError(f"seq1 must be 1-dimensional, got shape {a.shape}")
    if b.ndim != 1:
        raise ValueError(f"seq2 must be 1-dimensional, got shape {b.shape}")
    if len(a) == 0 or len(b) == 0:
        raise ValueError("Sequences cannot be empty")
    return float(_krill().dtw_distance(a, b, use_gpu=_use_gpu(use_cuda)))


def dtw_pairwise(sequences: Any, use_cuda: Optional[bool] = None, num_threads: int = 0) -> NDArray[np.float64]:
    """Symmetric ``(N, N)`` distance matrix of N signals of equal length (an ``(N, L)`` array)."""
    if isinstance(sequences, (list, tuple)):
        lengths = {len(s) for s in sequences}
        if len(lengths) > 1:
            raise ValueError(f"All sequences must have the same length; got lengths {sorted(lengths)}")
    arr = np.ascontiguousarray(np.asarray(sequences, dtype=np.float32))
    if arr.ndim != 2:
        raise ValueError(f"sequences must be 2D array, got shape {arr.shape}")
    if arr.shape[0] < 2:
        raise ValueError(f"Need at least 2 sequences, got {arr.shape[0]}")
    if arr.shape[1] == 0:
        raise ValueError("Sequence length cannot be 0")
    out = _krill().dtw_pairwise(arr, use_gpu=_use_gpu(use_cuda), num_threads=num_threads)
    return np.asarray(out, dtype=np.float64)


def dtw_pairwise_varlen(signals: list, use_cuda: Optional[bool] = None, num_threads: int = 0) -> NDArray[np.float64]:
    """Symmetric ``(N, N)`` distance matrix of N signals of possibly different lengths."""
    prepped = [_as_signal(s) for s in signals]
    if len(prepped) < 2:
        raise ValueError(f"Need at least 2 signals, got {len(prepped)}")
    if any(len(s) == 0 for s in prepped):
        raise ValueError("All signals must be non-empty")
    out = _krill().dtw_pairwise_varlen(prepped, use_gpu=_use_gpu(use_cuda), num_threads=num_threads)
    return np.asarray(out, dtype=np.float64)


def dtw_multi_position_pairwise(
    position_signals: list[list[np.ndarray]],
    use_cuda: Optional[bool] = None,
    num_streams: int = 16,
    device_id: int = 0,
    num_threads: int = 0,
) -> list[np.ndarray]:
    """Pairwise distance matrices for many positions in one call.

    Parameters
    ----------
    position_signals : list of list of numpy.ndarray
        ``position_signals[p][r]`` is the 1-D signal of read ``r`` at
        position ``p``.
    use_cuda : bool or None
        Backend (see the module docstring).
    num_streams, device_id : int
        GPU only: concurrent CUDA streams and device index.
    num_threads : int
        CPU only: threads (``0`` = all CPUs the process may use).

    Returns
    -------
    list of numpy.ndarray
        One symmetric ``(n_p, n_p)`` float64 matrix per position.
    """
    if len(position_signals) < 1:
        raise ValueError("Need at least 1 position, got 0")
    prepped = [[_as_signal(s) for s in pos_sigs] for pos_sigs in position_signals]
    if any(len(s) == 0 for pos_sigs in prepped for s in pos_sigs):
        raise ValueError("All signals must be non-empty")
    out = _krill().dtw_multi_position_pairwise(
        prepped, use_gpu=_use_gpu(use_cuda), num_streams=num_streams, device_id=device_id,
        num_threads=num_threads,
    )
    return [np.asarray(m, dtype=np.float64) for m in out]


# ---------------------------------------------------------------------------
# GPU sizing helpers (no CUDA calls)
# ---------------------------------------------------------------------------

def _select_bucket(min_len: int, max_len: int) -> int:
    """Kernel width for a group of signals: mixed lengths need one slot of
    padding beyond the longest signal, equal lengths may fill the width."""
    need = max_len if min_len == max_len else max_len + 1
    for b in _BUCKETS:
        if need <= b:
            return b
    return _BUCKETS[-1]


def estimate_gpu_memory(position_signals: list[list[np.ndarray]]) -> int:
    """Estimated device memory (bytes) of one multi-position pairwise call.

    The GPU backend holds the padded signals (``sum(n_p * width_p)`` floats)
    and the result (``sum(n_p ** 2)`` floats); no cost matrix is allocated.
    """
    total_seqs = sum(len(ps) for ps in position_signals)
    input_floats = 0
    for ps in position_signals:
        if not ps:
            continue
        lengths = [len(s) for s in ps]
        input_floats += len(ps) * _select_bucket(min(lengths), max(lengths))
    input_bytes = input_floats * 4
    output_bytes = sum(len(ps) ** 2 for ps in position_signals) * 4
    lengths_bytes = total_seqs * 8
    return int((input_bytes + output_bytes + lengths_bytes) * 1.2)  # 20% headroom


def get_device_count() -> int:
    """Number of visible CUDA devices."""
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            return len([line for line in result.stdout.strip().split('\n') if line.strip()])
    except Exception:
        pass
    return 1 if is_available() else 0


def get_per_device_memory() -> list[int]:
    """Total GPU memory in bytes for each visible CUDA device."""
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=memory.total',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            lines = [line.strip() for line in result.stdout.strip().split('\n') if line.strip()]
            return [int(mb) * 1024 * 1024 for mb in lines]
    except Exception:
        pass
    if is_available():
        return [8 * 1024 ** 3]  # default 8 GB
    return []


__all__ = [
    "dtw_distance",
    "dtw_pairwise",
    "dtw_pairwise_varlen",
    "dtw_multi_position_pairwise",
    "estimate_gpu_memory",
    "is_available",
    "backend",
    "get_device_count",
    "get_per_device_memory",
]
