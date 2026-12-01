"""
Tests for the DTW module (baleen._dtw, computed by krill) on the CPU and, when present, the GPU.

These tests verify:
1. dtw_distance() and dtw_pairwise() work on the CPU
2. Backend reporting is accurate
3. Numerical correctness against known DTW properties
4. Input validation works on both paths
5. use_cuda parameter controls backend selection
"""

import sys
import warnings

import numpy as np
import pytest


class TestDTWDistanceCPU:
    """dtw_distance() must work without CUDA by falling back to CPU."""

    def test_identical_sequences_distance_zero(self):
        from baleen._dtw import dtw_distance

        seq = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
        dist = dtw_distance(seq, seq, use_cuda=False)
        assert dist == pytest.approx(0.0, abs=1e-6)

    def test_different_sequences_positive_distance(self):
        from baleen._dtw import dtw_distance

        seq1 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        seq2 = np.array([4.0, 5.0, 6.0], dtype=np.float32)
        dist = dtw_distance(seq1, seq2, use_cuda=False)
        assert dist > 0.0

    def test_symmetry(self):
        from baleen._dtw import dtw_distance

        rng = np.random.default_rng(42)
        seq1 = rng.standard_normal(50).astype(np.float32)
        seq2 = rng.standard_normal(50).astype(np.float32)
        d1 = dtw_distance(seq1, seq2, use_cuda=False)
        d2 = dtw_distance(seq2, seq1, use_cuda=False)
        assert d1 == pytest.approx(d2, abs=1e-5)

    def test_different_lengths(self):
        from baleen._dtw import dtw_distance

        seq1 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        seq2 = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
        dist = dtw_distance(seq1, seq2, use_cuda=False)
        assert isinstance(dist, float)
        assert dist >= 0.0

    def test_list_input(self):
        from baleen._dtw import dtw_distance

        dist = dtw_distance([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], use_cuda=False)
        assert dist == pytest.approx(0.0, abs=1e-6)

    def test_return_type_is_float(self):
        from baleen._dtw import dtw_distance

        seq1 = np.array([1.0, 2.0], dtype=np.float32)
        seq2 = np.array([3.0, 4.0], dtype=np.float32)
        dist = dtw_distance(seq1, seq2, use_cuda=False)
        assert isinstance(dist, float)

    def test_triangle_inequality(self):
        from baleen._dtw import dtw_distance

        rng = np.random.default_rng(123)
        a = rng.standard_normal(30).astype(np.float32)
        b = rng.standard_normal(30).astype(np.float32)
        c = rng.standard_normal(30).astype(np.float32)
        d_ac = dtw_distance(a, c, use_cuda=False)
        d_ab = dtw_distance(a, b, use_cuda=False)
        d_bc = dtw_distance(b, c, use_cuda=False)
        assert d_ac <= d_ab + d_bc + 1e-5


class TestDTWPairwiseCPU:
    """dtw_pairwise() must work without CUDA by falling back to CPU."""

    def test_pairwise_shape(self):
        from baleen._dtw import dtw_pairwise

        rng = np.random.default_rng(42)
        sequences = rng.standard_normal((5, 20)).astype(np.float32)
        result = dtw_pairwise(sequences, use_cuda=False)
        assert result.shape == (5, 5)

    def test_pairwise_diagonal_zero(self):
        from baleen._dtw import dtw_pairwise

        rng = np.random.default_rng(42)
        sequences = rng.standard_normal((4, 15)).astype(np.float32)
        result = dtw_pairwise(sequences, use_cuda=False)
        np.testing.assert_allclose(np.diag(result), 0.0, atol=1e-6)

    def test_pairwise_symmetric(self):
        from baleen._dtw import dtw_pairwise

        rng = np.random.default_rng(42)
        sequences = rng.standard_normal((4, 15)).astype(np.float32)
        result = dtw_pairwise(sequences, use_cuda=False)
        np.testing.assert_allclose(result, result.T, atol=1e-5)

    def test_pairwise_nonnegative(self):
        from baleen._dtw import dtw_pairwise

        rng = np.random.default_rng(42)
        sequences = rng.standard_normal((3, 10)).astype(np.float32)
        result = dtw_pairwise(sequences, use_cuda=False)
        assert np.all(result >= -1e-6)

    def test_pairwise_return_type(self):
        from baleen._dtw import dtw_pairwise

        sequences = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
        result = dtw_pairwise(sequences, use_cuda=False)
        assert isinstance(result, np.ndarray)

    def test_pairwise_consistent_with_distance(self):
        from baleen._dtw import dtw_distance, dtw_pairwise

        rng = np.random.default_rng(42)
        sequences = rng.standard_normal((3, 10)).astype(np.float32)
        matrix = dtw_pairwise(sequences, use_cuda=False)

        for i in range(3):
            for j in range(3):
                expected = dtw_distance(sequences[i], sequences[j], use_cuda=False)
                assert matrix[i, j] == pytest.approx(expected, abs=1e-4), (
                    f"matrix[{i},{j}]={matrix[i,j]} != dtw_distance={expected}"
                )


class TestInputValidationCPU:
    """Input validation must still work on the CPU path."""

    def test_empty_sequence_raises(self):
        from baleen._dtw import dtw_distance

        with pytest.raises(ValueError, match="empty"):
            dtw_distance(np.array([], dtype=np.float32), np.array([1.0], dtype=np.float32))

    def test_2d_sequence_raises(self):
        from baleen._dtw import dtw_distance

        with pytest.raises(ValueError, match="1-dimensional"):
            dtw_distance(
                np.array([[1.0, 2.0]], dtype=np.float32),
                np.array([1.0, 2.0], dtype=np.float32),
            )

    def test_pairwise_1d_raises(self):
        from baleen._dtw import dtw_pairwise

        with pytest.raises(ValueError, match="2D"):
            dtw_pairwise(np.array([1.0, 2.0, 3.0], dtype=np.float32))

    def test_pairwise_single_sequence_raises(self):
        from baleen._dtw import dtw_pairwise

        with pytest.raises(ValueError, match="at least 2"):
            dtw_pairwise(np.array([[1.0, 2.0, 3.0]], dtype=np.float32))

    def test_pairwise_zero_length_raises(self):
        from baleen._dtw import dtw_pairwise

        with pytest.raises(ValueError, match="0"):
            dtw_pairwise(np.zeros((3, 0), dtype=np.float32))


class TestBackendReporting:
    """Backend selection and reporting."""

    def test_backend_is_cuda_or_cpu(self):
        from baleen._dtw import backend

        assert backend() in ("cuda", "cpu")

    def test_backend_matches_is_available(self):
        from baleen._dtw import backend, is_available

        assert isinstance(is_available(), bool)
        assert backend() == ("cuda" if is_available() else "cpu")

    def test_missing_krill_is_reported(self, monkeypatch):
        """Without krill there is no DTW: a clear error, not a fallback."""
        import baleen._dtw as dtw

        def missing():
            raise RuntimeError("krill is not installed or cannot be imported")

        monkeypatch.setattr(dtw, "_krill_module", None)
        monkeypatch.setattr(dtw, "check_krill", missing)
        assert dtw.is_available() is False and dtw.backend() == "cpu"
        with pytest.raises(RuntimeError, match="krill is not installed"):
            dtw.dtw_distance(np.array([1.0, 2.0], dtype=np.float32), np.array([1.0], dtype=np.float32), use_cuda=False)


# ---------------------------------------------------------------------------
# use_cuda parameter
# ---------------------------------------------------------------------------

class TestUseCudaParameter:
    """use_cuda parameter must control backend dispatch."""

    def test_use_cuda_false_forces_cpu(self):
        """use_cuda=False must use CPU even if CUDA is available."""
        from baleen._dtw import dtw_distance

        seq1 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        seq2 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        dist = dtw_distance(seq1, seq2, use_cuda=False)
        assert dist == pytest.approx(0.0, abs=1e-6)

    def test_use_cuda_none_auto_selects(self):
        """use_cuda=None (default) must auto-select based on availability."""
        from baleen._dtw import dtw_distance

        seq1 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        seq2 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        try:
            dist = dtw_distance(seq1, seq2, use_cuda=None)
        except RuntimeError as e:
            if "CUDA" in str(e):
                pytest.skip("CUDA kernel execution failed (driver/arch mismatch)")
            raise
        assert dist == pytest.approx(0.0, abs=1e-6)

    def test_use_cuda_true_raises_without_gpu(self):
        """use_cuda=True must raise RuntimeError if CUDA is not available."""
        from baleen._dtw import dtw_distance, is_available

        if not is_available():
            with pytest.raises(RuntimeError, match="CUDA"):
                dtw_distance(
                    np.array([1.0, 2.0], dtype=np.float32),
                    np.array([1.0, 2.0], dtype=np.float32),
                    use_cuda=True,
                )

    def test_pairwise_use_cuda_false_forces_cpu(self):
        """use_cuda=False on dtw_pairwise must use CPU."""
        from baleen._dtw import dtw_pairwise

        sequences = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
        result = dtw_pairwise(sequences, use_cuda=False)
        assert result.shape == (3, 3)
        np.testing.assert_allclose(np.diag(result), 0.0, atol=1e-6)

    def test_pairwise_use_cuda_true_raises_without_gpu(self):
        """use_cuda=True on dtw_pairwise must raise if no CUDA."""
        from baleen._dtw import dtw_pairwise, is_available

        if not is_available():
            with pytest.raises(RuntimeError, match="CUDA"):
                dtw_pairwise(
                    np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
                    use_cuda=True,
                )

    def test_cpu_and_default_produce_same_result(self):
        """use_cuda=False and use_cuda=None must produce identical results on CPU."""
        from baleen._dtw import dtw_distance, is_available

        if not is_available():
            rng = np.random.default_rng(99)
            seq1 = rng.standard_normal(30).astype(np.float32)
            seq2 = rng.standard_normal(30).astype(np.float32)
            d_auto = dtw_distance(seq1, seq2, use_cuda=None)
            d_cpu = dtw_distance(seq1, seq2, use_cuda=False)
            assert d_auto == pytest.approx(d_cpu, abs=1e-10)


# ---------------------------------------------------------------------------
# dtw_pairwise_varlen on CPU
# ---------------------------------------------------------------------------

class TestDTWPairwiseVarlenCPU:

    def test_basic_variable_lengths(self):
        from baleen._dtw import dtw_pairwise_varlen

        signals = [
            np.array([1.0, 2.0], dtype=np.float32),
            np.array([1.0, 2.0, 3.0], dtype=np.float32),
            np.array([2.0], dtype=np.float32),
        ]
        result = dtw_pairwise_varlen(signals, use_cuda=False)
        assert result.shape == (3, 3)
        np.testing.assert_allclose(np.diag(result), 0.0, atol=1e-6)
        assert np.allclose(result, result.T)

    def test_consistent_with_dtw_distance(self):
        from baleen._dtw import dtw_distance, dtw_pairwise_varlen

        signals = [
            np.array([1.0, 2.0, 3.0], dtype=np.float32),
            np.array([4.0, 5.0], dtype=np.float32),
            np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32),
        ]
        matrix = dtw_pairwise_varlen(signals, use_cuda=False)
        for i in range(3):
            for j in range(i + 1, 3):
                expected = dtw_distance(signals[i], signals[j], use_cuda=False)
                np.testing.assert_allclose(
                    matrix[i, j], expected, rtol=1e-5,
                    err_msg=f"Mismatch at ({i},{j})",
                )

    def test_many_variable_length_signals(self):
        from baleen._dtw import dtw_pairwise_varlen

        rng = np.random.RandomState(42)
        signals = [
            rng.randn(rng.randint(5, 30)).astype(np.float32)
            for _ in range(15)
        ]
        matrix = dtw_pairwise_varlen(signals, use_cuda=False)
        assert matrix.shape == (15, 15)
        np.testing.assert_allclose(np.diag(matrix), 0.0, atol=1e-6)
        assert np.allclose(matrix, matrix.T)
        off_diag = matrix[np.triu_indices(15, k=1)]
        assert np.all(off_diag > 0.0)

    def test_single_signal_raises(self):
        from baleen._dtw import dtw_pairwise_varlen

        with pytest.raises(ValueError, match="at least 2"):
            dtw_pairwise_varlen(
                [np.array([1.0, 2.0], dtype=np.float32)],
                use_cuda=False,
            )

    def test_empty_signal_raises(self):
        from baleen._dtw import dtw_pairwise_varlen

        with pytest.raises(ValueError, match="non-empty"):
            dtw_pairwise_varlen(
                [
                    np.array([], dtype=np.float32),
                    np.array([1.0], dtype=np.float32),
                ],
                use_cuda=False,
            )

    def test_use_cuda_true_raises_without_gpu(self):
        from baleen._dtw import dtw_pairwise_varlen, is_available

        if not is_available():
            with pytest.raises(RuntimeError, match="CUDA"):
                dtw_pairwise_varlen(
                    [
                        np.array([1.0, 2.0], dtype=np.float32),
                        np.array([3.0, 4.0], dtype=np.float32),
                    ],
                    use_cuda=True,
                )

    def test_identical_signals_zero_distance(self):
        from baleen._dtw import dtw_pairwise_varlen

        sig = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
        result = dtw_pairwise_varlen([sig, sig.copy()], use_cuda=False)
        assert result.shape == (2, 2)
        np.testing.assert_allclose(result, 0.0, atol=1e-6)


# ---------------------------------------------------------------------------
# dtw_multi_position_pairwise on CPU
# ---------------------------------------------------------------------------

class TestMultiPositionBatchCPU:
    """dtw_multi_position_pairwise must produce same results as per-position calls."""

    def test_batch_matches_individual(self):
        """Batch result must match individual dtw_pairwise_varlen calls."""
        from baleen._dtw import dtw_multi_position_pairwise, dtw_pairwise_varlen

        rng = np.random.default_rng(42)
        position_signals = [
            [rng.standard_normal(rng.integers(5, 20)).astype(np.float32) for _ in range(4)],
            [rng.standard_normal(rng.integers(5, 20)).astype(np.float32) for _ in range(6)],
            [rng.standard_normal(rng.integers(5, 20)).astype(np.float32) for _ in range(3)],
        ]

        batch_results = dtw_multi_position_pairwise(position_signals, use_cuda=False)

        assert len(batch_results) == 3
        for p, signals in enumerate(position_signals):
            expected = dtw_pairwise_varlen(signals, use_cuda=False)
            np.testing.assert_allclose(
                batch_results[p], expected, rtol=1e-5,
                err_msg=f"Position {p} mismatch",
            )

    def test_single_position(self):
        from baleen._dtw import dtw_multi_position_pairwise, dtw_pairwise_varlen

        signals = [
            np.array([1.0, 2.0, 3.0], dtype=np.float32),
            np.array([4.0, 5.0], dtype=np.float32),
        ]
        batch_results = dtw_multi_position_pairwise([signals], use_cuda=False)
        expected = dtw_pairwise_varlen(signals, use_cuda=False)
        np.testing.assert_allclose(batch_results[0], expected, rtol=1e-5)

    def test_position_with_one_signal(self):
        """Position with n=1 should produce a 1x1 zero matrix."""
        from baleen._dtw import dtw_multi_position_pairwise

        position_signals = [
            [np.array([1.0, 2.0], dtype=np.float32)],  # n=1
            [np.array([1.0, 2.0], dtype=np.float32),
             np.array([3.0, 4.0], dtype=np.float32)],  # n=2
        ]
        results = dtw_multi_position_pairwise(position_signals, use_cuda=False)
        assert results[0].shape == (1, 1)
        assert results[0][0, 0] == 0.0
        assert results[1].shape == (2, 2)

    def test_many_positions(self):
        from baleen._dtw import dtw_multi_position_pairwise

        rng = np.random.default_rng(99)
        position_signals = [
            [rng.standard_normal(rng.integers(3, 15)).astype(np.float32)
             for _ in range(rng.integers(2, 8))]
            for _ in range(20)
        ]
        results = dtw_multi_position_pairwise(position_signals, use_cuda=False)
        assert len(results) == 20
        for p, (matrix, signals) in enumerate(zip(results, position_signals)):
            n = len(signals)
            assert matrix.shape == (n, n)
            np.testing.assert_allclose(np.diag(matrix), 0.0, atol=1e-6)
            assert np.allclose(matrix, matrix.T)

    def test_empty_list_raises(self):
        from baleen._dtw import dtw_multi_position_pairwise

        with pytest.raises(ValueError, match="at least 1"):
            dtw_multi_position_pairwise([], use_cuda=False)

    def test_use_cuda_true_raises_without_gpu(self):
        from baleen._dtw import dtw_multi_position_pairwise, is_available

        if not is_available():
            signals = [[np.array([1.0, 2.0], dtype=np.float32),
                         np.array([3.0, 4.0], dtype=np.float32)]]
            with pytest.raises(RuntimeError, match="CUDA"):
                dtw_multi_position_pairwise(signals, use_cuda=True)


# ---------------------------------------------------------------------------
# dtw_multi_position_pairwise on GPU (conditional)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    not __import__("baleen._dtw", fromlist=["is_available"]).is_available(),
    reason="CUDA not available",
)
class TestMultiPositionBatchGPU:
    """GPU batch DTW must produce same results as CPU."""

    def test_gpu_matches_cpu(self):
        from baleen._dtw import dtw_multi_position_pairwise

        rng = np.random.default_rng(42)
        position_signals = [
            [rng.standard_normal(rng.integers(5, 20)).astype(np.float32) for _ in range(4)],
            [rng.standard_normal(rng.integers(5, 20)).astype(np.float32) for _ in range(6)],
            [rng.standard_normal(rng.integers(5, 20)).astype(np.float32) for _ in range(3)],
        ]

        cpu_results = dtw_multi_position_pairwise(position_signals, use_cuda=False)
        gpu_results = dtw_multi_position_pairwise(position_signals, use_cuda=True)

        for p in range(3):
            np.testing.assert_allclose(
                gpu_results[p], cpu_results[p], rtol=1e-4,
                err_msg=f"Position {p}: GPU != CPU",
            )

    def test_gpu_many_positions(self):
        """Stress test: 50 positions to verify stream concurrency works."""
        from baleen._dtw import dtw_multi_position_pairwise

        rng = np.random.default_rng(123)
        position_signals = [
            [rng.standard_normal(rng.integers(5, 30)).astype(np.float32)
             for _ in range(rng.integers(3, 15))]
            for _ in range(50)
        ]

        gpu_results = dtw_multi_position_pairwise(position_signals, use_cuda=True, num_streams=16)
        cpu_results = dtw_multi_position_pairwise(position_signals, use_cuda=False)

        for p in range(50):
            np.testing.assert_allclose(
                gpu_results[p], cpu_results[p], rtol=1e-4,
                err_msg=f"Position {p}: GPU != CPU",
            )

    def test_gpu_different_stream_counts(self):
        """Verify correctness with different numbers of streams."""
        from baleen._dtw import dtw_multi_position_pairwise

        rng = np.random.default_rng(77)
        position_signals = [
            [rng.standard_normal(rng.integers(5, 15)).astype(np.float32) for _ in range(5)]
            for _ in range(10)
        ]

        cpu_results = dtw_multi_position_pairwise(position_signals, use_cuda=False)
        for nstreams in [1, 4, 8, 16, 32]:
            gpu_results = dtw_multi_position_pairwise(
                position_signals, use_cuda=True, num_streams=nstreams,
            )
            for p in range(10):
                np.testing.assert_allclose(
                    gpu_results[p], cpu_results[p], rtol=1e-4,
                    err_msg=f"Position {p}, streams={nstreams}: GPU != CPU",
                )
