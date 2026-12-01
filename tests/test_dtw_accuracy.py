"""DTW distances must equal an independent implementation, on every backend.

The reference below is a plain dynamic programme (squared-euclidean local
cost, three-neighbour recurrence, final square root).  The CPU backend is
always tested; the GPU backend when krill's CUDA build and a device are
present.  On the GPU a signal longer than the kernel width is resampled
first, which the tests mirror.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import resample

from baleen import _dtw
from baleen._dtw import _select_bucket, estimate_gpu_memory

BACKENDS = [False] + ([True] if _dtw.is_available() else [])
needs_gpu = pytest.mark.skipif(not _dtw.is_available(), reason="GPU DTW not available")


def ref_dtw(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    prev = np.full(len(b) + 1, np.inf); prev[0] = 0.0
    for x in a:
        cur = np.full(len(b) + 1, np.inf)
        cost = (x - b) ** 2
        for j in range(1, len(b) + 1):
            cur[j] = cost[j - 1] + min(prev[j - 1], prev[j], cur[j - 1])
        prev = cur
    return float(np.sqrt(prev[-1]))


def ref_matrix(signals: list) -> np.ndarray:
    n = len(signals)
    out = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            out[i, j] = out[j, i] = ref_dtw(signals[i], signals[j])
    return out


def as_gpu_sees(signals: list) -> list:
    """Signals after the GPU's resampling of over-long ones (2047 samples, 2046 for mixed lengths)."""
    lengths = {len(s) for s in signals}
    limit = 2047 if len(lengths) == 1 else 2046
    return [resample(np.asarray(s, np.float64), limit).astype(np.float32) if len(s) > limit else s for s in signals]


def signals(rng: np.random.Generator, lengths, offset: float = 95.0) -> list:
    return [(rng.normal(offset, 12.0, int(n))).astype(np.float32) for n in lengths]


def expected(sigs: list, use_cuda: bool) -> np.ndarray:
    return ref_matrix(as_gpu_sees(sigs) if use_cuda else sigs)


# ----------------------------------------------------------------------------- sizing rules (no DTW)
class TestBucketSelection:
    @pytest.mark.parametrize("min_len, max_len, bucket", [
        (100, 100, 127),
        (127, 127, 127),      # equal lengths may fill the width
        (100, 126, 127),
        (100, 127, 255),      # mixed lengths need a spare padding slot
        (10, 1023, 2047),
        (2047, 2047, 2047),
        (10, 2046, 2047),
    ])
    def test_select_bucket(self, min_len, max_len, bucket):
        assert _select_bucket(min_len, max_len) == bucket

    def test_estimate_uses_per_position_bucket(self):
        short = [np.zeros(100, np.float32)] * 4          # bucket 127
        long = [np.zeros(n, np.float32) for n in (600, 900)]  # bucket 1023
        total = (4 * 127 + 2 * 1023) * 4 + (16 + 4) * 4 + 6 * 8
        assert estimate_gpu_memory([short, long]) == int(total * 1.2)


# ----------------------------------------------------------------------------- distances
@pytest.mark.parametrize("use_cuda", BACKENDS, ids=lambda b: "gpu" if b else "cpu")
class TestMatchesReference:
    @pytest.mark.parametrize("offset", [0.0, 95.0])     # z-like values and pA-like values
    def test_short_ragged_groups(self, use_cuda, offset):
        rng = np.random.default_rng(1)
        groups = [signals(rng, rng.integers(1, 40, 9), offset) for _ in range(12)]
        got = _dtw.dtw_multi_position_pairwise(groups, use_cuda=use_cuda)
        for sigs, m in zip(groups, got):
            np.testing.assert_allclose(m, ref_matrix(sigs), rtol=1e-4, atol=1e-3)
            assert np.array_equal(m, m.T) and not np.diag(m).any()

    def test_signals_of_one_sample(self, use_cuda):
        rng = np.random.default_rng(2)
        sigs = signals(rng, [1] * 6 + [1, 30, 2])
        np.testing.assert_allclose(_dtw.dtw_pairwise_varlen(sigs, use_cuda=use_cuda), ref_matrix(sigs), rtol=1e-4, atol=1e-3)

    @pytest.mark.parametrize("width", [127, 255, 511])
    def test_lengths_around_a_kernel_width(self, use_cuda, width):
        """A signal that fills a kernel exactly, next to shorter and longer ones (the padding cases)."""
        rng = np.random.default_rng(width)
        sigs = signals(rng, [width - 1, width, width, width + 1, 40])
        np.testing.assert_allclose(_dtw.dtw_pairwise_varlen(sigs, use_cuda=use_cuda), ref_matrix(sigs), rtol=1e-4, atol=1e-2)

    def test_positions_are_independent(self, use_cuda):
        rng = np.random.default_rng(3)
        groups = [signals(rng, [20, 25, 30]), signals(rng, [200, 260, 100, 90]), signals(rng, [5, 6])]
        together = _dtw.dtw_multi_position_pairwise(groups, use_cuda=use_cuda)
        for sigs, m in zip(groups, together):
            np.testing.assert_allclose(m, _dtw.dtw_pairwise_varlen(sigs, use_cuda=use_cuda), rtol=1e-6, atol=1e-6)

    def test_entry_points_agree(self, use_cuda):
        rng = np.random.default_rng(4)
        sigs = signals(rng, [64] * 5)
        m = _dtw.dtw_pairwise(np.stack(sigs), use_cuda=use_cuda)
        np.testing.assert_allclose(m, ref_matrix(sigs), rtol=1e-4, atol=1e-3)
        assert _dtw.dtw_distance(sigs[0], sigs[3], use_cuda=use_cuda) == pytest.approx(m[0, 3], rel=1e-5)

    def test_longer_than_the_widest_kernel(self, use_cuda):
        """The GPU resamples above 2047 (2046 for mixed lengths); the CPU uses the full signals."""
        rng = np.random.default_rng(5)
        sigs = signals(rng, [2300, 2047, 300])
        got = _dtw.dtw_pairwise_varlen(sigs, use_cuda=use_cuda)
        np.testing.assert_allclose(got, expected(sigs, use_cuda), rtol=1e-4, atol=1e-2)


@needs_gpu
class TestGpuEqualsCpu:
    def test_realistic_position_groups(self):
        rng = np.random.default_rng(6)
        groups = [signals(rng, rng.integers(30, 400, 30)) for _ in range(20)]
        gpu = _dtw.dtw_multi_position_pairwise(groups, use_cuda=True)
        cpu = _dtw.dtw_multi_position_pairwise(groups, use_cuda=False)
        for g, c in zip(gpu, cpu):
            np.testing.assert_allclose(g, c, rtol=1e-4, atol=1e-2)

    def test_stream_count_does_not_change_results(self):
        rng = np.random.default_rng(7)
        groups = [signals(rng, rng.integers(20, 120, 12)) for _ in range(30)]
        one = _dtw.dtw_multi_position_pairwise(groups, use_cuda=True, num_streams=1)
        many = _dtw.dtw_multi_position_pairwise(groups, use_cuda=True, num_streams=16)
        for a, b in zip(one, many):
            assert np.array_equal(a, b)
