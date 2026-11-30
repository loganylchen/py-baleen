"""Tests for baleen.eventalign._inputs (index staging for BLOW5 / FASTA)."""

from __future__ import annotations

import importlib
import os
from pathlib import Path

import numpy as np
import pytest

from baleen.eventalign._inputs import ensure_blow5_index, ensure_fasta_index

pyslow5 = pytest.importorskip("pyslow5")
pysam = importlib.import_module("pysam")


def _write_blow5(path: Path, n_reads: int = 3) -> None:
    writer = pyslow5.Open(str(path), "w")
    writer.write_header({k: "x" for k in writer.get_empty_header()})
    for i in range(n_reads):
        rec = writer.get_empty_record()
        rec.update(
            read_id=f"read{i}", read_group=0, digitisation=8192.0, offset=10.0,
            range=1400.0, sampling_rate=3012.0, len_raw_signal=20,
            signal=np.arange(20, dtype=np.int16),
        )
        writer.write_record(rec)
    writer.close()


def _readable(path: Path) -> list[str]:
    handle = pyslow5.Open(str(path), "r")
    try:
        return sorted(handle.get_read_ids()[0])
    finally:
        handle.close()


@pytest.fixture
def read_only_dir(tmp_path: Path):
    d = tmp_path / "ro"
    d.mkdir()
    yield d
    os.chmod(d, 0o755)


class TestEnsureBlow5Index:
    def test_writable_dir_indexes_in_place(self, tmp_path: Path) -> None:
        blow5 = tmp_path / "a.blow5"
        _write_blow5(blow5)
        out = ensure_blow5_index(blow5, tmp_path / "stage")
        assert out == blow5
        assert Path(f"{blow5}.idx").exists()
        assert not (tmp_path / "stage").exists()

    def test_existing_index_is_reused(self, tmp_path: Path) -> None:
        blow5 = tmp_path / "a.blow5"
        _write_blow5(blow5)
        ensure_blow5_index(blow5, tmp_path / "stage")
        mtime = Path(f"{blow5}.idx").stat().st_mtime_ns
        assert ensure_blow5_index(blow5, tmp_path / "stage") == blow5
        assert Path(f"{blow5}.idx").stat().st_mtime_ns == mtime

    def test_stale_adjacent_index_is_rebuilt(self, tmp_path: Path) -> None:
        blow5 = tmp_path / "a.blow5"
        _write_blow5(blow5, n_reads=2)
        ensure_blow5_index(blow5, tmp_path / "stage")
        # Replace the signal file; the old index now describes the wrong file.
        _write_blow5(blow5, n_reads=4)
        idx = Path(f"{blow5}.idx")
        os.utime(idx, ns=(blow5.stat().st_mtime_ns - 10**9,) * 2)
        assert ensure_blow5_index(blow5, tmp_path / "stage") == blow5
        assert _readable(blow5) == ["read0", "read1", "read2", "read3"]

    def test_stale_index_in_read_only_dir_is_staged(self, tmp_path: Path, read_only_dir: Path) -> None:
        blow5 = read_only_dir / "a.blow5"
        _write_blow5(blow5, n_reads=2)
        ensure_blow5_index(blow5, tmp_path / "unused")
        _write_blow5(blow5, n_reads=3)
        os.utime(Path(f"{blow5}.idx"), ns=(blow5.stat().st_mtime_ns - 10**9,) * 2)
        os.chmod(read_only_dir, 0o555)
        if os.access(read_only_dir, os.W_OK):
            pytest.skip("running as a user that can write to read-only directories")
        out = ensure_blow5_index(blow5, tmp_path / "stage")
        assert out.is_symlink()
        assert _readable(out) == ["read0", "read1", "read2"]

    def test_read_only_dir_uses_staged_symlink(self, tmp_path: Path, read_only_dir: Path) -> None:
        blow5 = read_only_dir / "a.blow5"
        _write_blow5(blow5)
        os.chmod(read_only_dir, 0o555)
        if os.access(read_only_dir, os.W_OK):
            pytest.skip("running as a user that can write to read-only directories")
        stage = tmp_path / "stage"
        out = ensure_blow5_index(blow5, stage)
        assert out.parent == stage and out.is_symlink()
        assert Path(f"{out}.idx").exists()
        assert not Path(f"{blow5}.idx").exists()
        assert _readable(out) == ["read0", "read1", "read2"]
        # Second call reuses the staged index.
        assert ensure_blow5_index(blow5, stage) == out

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            ensure_blow5_index(tmp_path / "nope.blow5", tmp_path / "stage")


class TestEnsureFastaIndex:
    def test_writable_dir(self, tmp_path: Path) -> None:
        fa = tmp_path / "ref.fa"
        fa.write_text(">c1\nACGTACGT\n>c2\nGGGG\n")
        out = ensure_fasta_index(fa, tmp_path / "stage")
        assert out == fa and Path(f"{fa}.fai").exists()

    def test_bgzip_needs_gzi(self, tmp_path: Path) -> None:
        plain = tmp_path / "ref.fa"
        plain.write_text(">c1\nACGTACGTAC\n")
        pysam.tabix_compress(str(plain), str(tmp_path / "ref.fa.gz"))
        gz = tmp_path / "ref.fa.gz"
        ensure_fasta_index(gz, tmp_path / "stage")
        gzi = Path(f"{gz}.gzi")
        assert Path(f"{gz}.fai").exists() and gzi.exists()
        gzi.unlink()  # .fai alone is not enough for random access
        ensure_fasta_index(gz, tmp_path / "stage")
        assert gzi.exists()
        with pysam.FastaFile(str(gz)) as handle:
            assert handle.fetch("c1") == "ACGTACGTAC"

    def test_read_only_dir(self, tmp_path: Path, read_only_dir: Path) -> None:
        fa = read_only_dir / "ref.fa"
        fa.write_text(">c1\nACGTACGT\n")
        os.chmod(read_only_dir, 0o555)
        if os.access(read_only_dir, os.W_OK):
            pytest.skip("running as a user that can write to read-only directories")
        out = ensure_fasta_index(fa, tmp_path / "stage")
        assert out.is_symlink() and Path(f"{out}.fai").exists()
        with pysam.FastaFile(str(out)) as handle:
            assert handle.fetch("c1") == "ACGTACGT"
