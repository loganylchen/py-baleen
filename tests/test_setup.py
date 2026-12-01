"""
Tests for baleen package setup and installation.

These tests verify:
1. The package is importable after installation
2. DTW (from krill) works without a GPU
3. Package metadata is correct
4. The public API surface is as expected
"""

import importlib
import subprocess
import sys

import pytest


class TestPackageImport:
    """Test that the baleen package can be imported."""

    def test_import_baleen(self):
        """The top-level 'baleen' package must be importable."""
        import baleen

        assert baleen is not None

    def test_dtw_module_has_public_api(self):
        """The DTW module must expose the expected public symbols."""
        from baleen import _dtw

        for name in ["dtw_distance", "dtw_pairwise", "dtw_pairwise_varlen", "dtw_multi_position_pairwise",
                     "is_available", "backend", "estimate_gpu_memory"]:
            assert hasattr(_dtw, name), f"Missing public API: {name}"

    def test_no_compiled_extension(self):
        """Baleen is pure Python: its DTW comes from krill."""
        import baleen

        assert not hasattr(baleen, "_cuda_dtw")
        with pytest.raises(ImportError):
            importlib.import_module("baleen._cuda_dtw")


class TestDtwWithoutGpu:
    """The CPU backend must work on machines without a GPU."""

    def test_dtw_distance_on_cpu(self):
        import numpy as np

        from baleen._dtw import dtw_distance

        dist = dtw_distance(np.array([1.0, 2.0], dtype=np.float32), np.array([1.0, 2.0], dtype=np.float32), use_cuda=False)
        assert isinstance(dist, float) and dist == 0.0

    def test_dtw_pairwise_on_cpu(self):
        import numpy as np

        from baleen._dtw import dtw_pairwise

        result = dtw_pairwise(np.random.randn(3, 10).astype(np.float32), use_cuda=False)
        assert result.shape == (3, 3)


class TestPackageMetadata:
    """Test that package metadata is correctly configured."""

    def test_pip_show_baleen(self):
        """pip show must recognize the installed package."""
        result = subprocess.run(
            [sys.executable, "-m", "pip", "show", "baleen"],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, f"pip show failed: {result.stderr}"
        assert "Name: baleen" in result.stdout

    def test_numpy_is_dependency(self):
        """numpy must be listed as a dependency."""
        result = subprocess.run(
            [sys.executable, "-m", "pip", "show", "baleen"],
            capture_output=True,
            text=True,
        )
        # Check Requires line includes numpy
        for line in result.stdout.splitlines():
            if line.startswith("Requires:"):
                assert "numpy" in line, f"numpy not in Requires: {line}"
                break
        else:
            pytest.fail("No 'Requires:' line found in pip show output")

    def test_krill_is_not_a_declared_dependency(self):
        """krill must be installed from its own index: the PyPI package of that
        name is an unrelated project, so it must never appear in the metadata."""
        result = subprocess.run(
            [sys.executable, "-m", "pip", "show", "baleen"],
            capture_output=True,
            text=True,
        )
        for line in result.stdout.splitlines():
            if line.startswith("Requires:"):
                names = [n.strip().lower() for n in line.split(":", 1)[1].split(",")]
                assert "krill" not in names and "tslearn" not in names, line
                assert "numba" in names, f"numba not in Requires: {line}"
                break
        else:
            pytest.fail("No 'Requires:' line found in pip show output")
