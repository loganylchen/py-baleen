"""Tests for baleen.eventalign._features and feature collection in the pipeline."""

from __future__ import annotations

import importlib
import pickle
from pathlib import Path

import numpy as np
import pytest

from baleen.eventalign._features import (
    CODE_DELETION,
    CODE_MATCH,
    CODE_MISMATCH,
    CODE_NONE,
    QUAL_NONE,
    basecall_observations,
    block_mean,
    distance_to_control,
    signal_features,
)
from baleen.eventalign._signal import PositionSignals

pysam = importlib.import_module("pysam")
REF = "ACGTTGCAAGCTTAGCCATGGTACCGATCGTAGCTAGGCTAACGTTGCAAGCTTAGCCATGGTACCGATCGTAGCTAGGC"


def _ps(pos: int, signals: dict[str, list[float]]) -> PositionSignals:
    ps = PositionSignals(contig="ctg", position=pos, reference_kmer="ACGTA", read_signals={})
    for name, sig in signals.items():
        ps.read_signals[name] = np.asarray(sig, dtype=np.float32)
        ps.read_names.append(name)
    return ps


def _read(name: str, seq: str, start: int, cigar: str, quals: list[int] | None = None):
    header = pysam.AlignmentHeader.from_dict({"SQ": [{"SN": "ctg", "LN": len(REF)}]})
    a = pysam.AlignedSegment(header)
    a.query_name, a.query_sequence, a.flag = name, seq, 0
    a.reference_id, a.reference_start, a.mapping_quality = 0, start, 60
    a.cigarstring = cigar
    if quals is not None:
        a.query_qualities = pysam.qualitystring_to_array("".join(chr(q + 33) for q in quals))
    return a


class TestHelpers:
    def test_block_mean(self) -> None:
        np.testing.assert_allclose(block_mean(np.arange(12, dtype=np.float32), 5), [2.0, 7.0])
        np.testing.assert_allclose(block_mean(np.array([1.0, 3.0], np.float32), 5), [2.0])
        assert block_mean(np.zeros(0, np.float32), 5).size == 0

    def test_distance_to_control(self) -> None:
        d = np.array([
            [0, 1, 2, 4],
            [1, 0, 6, 8],
            [2, 6, 0, 3],
            [4, 8, 3, 0],
        ], dtype=float)
        out = distance_to_control(d, n_native=2)
        np.testing.assert_allclose(out, [3.0, 7.0, 3.0, 3.0])

    def test_distance_to_control_single_control(self) -> None:
        out = distance_to_control(np.array([[0, 2.0], [2.0, 0]]), n_native=1)
        assert out[0] == 2.0 and np.isnan(out[1])


class TestSignalFeatures:
    def test_rows_columns_and_values(self) -> None:
        nat = {10: _ps(10, {"n1": [1, 2, 3], "n2": [5]}), 12: _ps(12, {"n1": [4, 4]})}
        ivt = {11: _ps(11, {"c1": [0, 2]})}
        t = signal_features(nat, ivt, ["n2", "n1", "nosig"], ["c1"])
        assert t.read_names == ["n2", "n1", "c1"]
        assert t.is_native.tolist() == [True, True, False]
        assert t.pos_offset == 9 and t.n_columns == 3
        assert t.ev_mean[1, t.column(10)] == pytest.approx(2.0)
        assert t.ev_sd[1, t.column(10)] == pytest.approx(np.std([1, 2, 3]))
        assert t.ev_dwell[1, t.column(12)] == 2
        assert t.ev_mean[2, t.column(11)] == pytest.approx(1.0)
        assert np.isnan(t.ev_mean[0, t.column(12)])
        assert (t.code == CODE_NONE).all() and (t.qual == QUAL_NONE).all()


class TestSharedReadNames:
    def test_same_name_in_both_conditions_kept_apart(self) -> None:
        nat = {10: _ps(10, {"r": [1.0, 1.0]})}
        ivt = {10: _ps(10, {"r": [5.0, 5.0]})}
        t = signal_features(nat, ivt, ["r"], ["r"])
        assert t.read_names == ["r", "r"] and t.is_native.tolist() == [True, False]
        col = t.column(10)
        assert t.ev_mean[0, col] == 1.0 and t.ev_mean[1, col] == 5.0
        alt = "A" if REF[9] != "A" else "C"
        basecall_observations(t, [_read("r", REF[9:12], 9, "3M")], REF, native=True)
        basecall_observations(t, [_read("r", alt + REF[10:12], 9, "3M")], REF, native=False)
        assert t.code[0, col] == CODE_MATCH and t.code[1, col] == CODE_MISMATCH


class TestBasecallObservations:
    def _table(self, names: list[str], lo: int, hi: int):
        nat = {p: _ps(p, {n: [1.0] for n in names}) for p in range(lo, hi + 1)}
        return signal_features(nat, {}, names, [])

    def test_match_mismatch_quality(self) -> None:
        seq = REF[10:20]
        seq = seq[:3] + ("A" if seq[3] != "A" else "C") + seq[4:]
        t = self._table(["r"], 1, len(REF))
        basecall_observations(t, [_read("r", seq, 10, "10M", quals=list(range(20, 30)))], REF, native=True)
        row = t.code[0]
        assert row[t.column(11)] == CODE_MATCH and row[t.column(14)] == CODE_MISMATCH
        assert t.qual[0, t.column(14)] == 23
        assert row[t.column(10)] == CODE_NONE and row[t.column(21)] == CODE_NONE

    def test_insertion_deletion_softclip_refskip(self) -> None:
        # 2S 4M 1I 3M 2D 3M 5N 2M starting at ref 20 (0-based)
        seq = "TT" + REF[20:24] + "G" + REF[24:27] + REF[29:32] + REF[37:39]
        t = self._table(["r"], 1, len(REF))
        basecall_observations(t, [_read("r", seq, 20, "2S4M1I3M2D3M5N2M")], REF, native=True)
        code, ins = t.code[0], t.ins[0]
        assert [code[t.column(p)] for p in range(21, 28)] == [CODE_MATCH] * 7
        assert ins[t.column(24)] == 1 and ins.sum() == 1  # insertion after ref base 24 (1-based)
        assert code[t.column(28)] == CODE_DELETION and code[t.column(29)] == CODE_DELETION
        assert [code[t.column(p)] for p in range(30, 33)] == [CODE_MATCH] * 3
        assert all(code[t.column(p)] == CODE_NONE for p in range(33, 38))  # N skip
        assert [code[t.column(p)] for p in (38, 39)] == [CODE_MATCH] * 2
        assert code[t.column(20)] == CODE_NONE  # soft-clipped bases occupy no reference

    def test_reads_outside_table_ignored(self) -> None:
        t = self._table(["r"], 15, 18)
        basecall_observations(t, [_read("other", REF[10:20], 10, "10M"), _read("r", REF[10:20], 10, "10M")], REF, native=True)
        assert t.code.shape == (1, 4) and (t.code[0] == CODE_MATCH).all()


class TestContigResultPickle:
    def test_old_pickle_without_features_loads(self) -> None:
        pipeline = importlib.import_module("baleen.eventalign._pipeline")
        cr = pipeline.ContigResult(contig="c", native_depth=1.0, ivt_depth=1.0, positions={})
        del cr.__dict__["features"]  # what an object pickled before the field existed looks like
        loaded = pickle.loads(pickle.dumps(cr))
        assert loaded.features is None


class TestCollectFeaturesInPipeline:
    def test_process_contig_attaches_features(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from tests.test_krill_backend import FakeAligner, TestStreamingPipelineWithKrill

        from baleen.eventalign import _bam
        from baleen.eventalign import _krill_backend as kb
        from baleen.eventalign import _pipeline

        monkeypatch.setattr(kb, "_get_aligner", lambda chemistry, num_thread: FakeAligner())
        p = TestStreamingPipelineWithKrill()._make_inputs(tmp_path, n_reads=6)
        stats = {"ctg": _bam.ContigStats("ctg", 6, 6.0)}
        common = dict(
            contig="ctg", contig_idx=1, total_contigs=1,
            native_bam=p["native_bam"], native_fastq=None, native_blow5=p["native_blow5"],
            ivt_bam=p["ivt_bam"], ivt_fastq=None, ivt_blow5=p["ivt_blow5"], ref_fasta=p["ref"],
            native_stats=stats, ivt_stats=stats, tmp_root=tmp_path / "tmp", use_cuda=False,
            padding=1, rna=True, kmer_model=None, extra_f5c_args=None, min_mapq=0,
            primary_only=True, cleanup_temp=True, num_cuda_streams=1, gpu_memory_bytes=10**9,
            show_progress=False, signal_backend="krill", chemistry="rna002",
        )
        _, plain = _pipeline._process_contig(**common)
        assert plain.features is None
        _, cr = _pipeline._process_contig(**common, collect_features=True)
        t = cr.features
        assert t is not None
        assert t.is_native.sum() == 6 and (~t.is_native).sum() == 6
        # same positions / matrices as without features
        assert sorted(cr.positions) == sorted(plain.positions)
        some = sorted(cr.positions)[5]
        col = t.column(some)
        assert np.isfinite(t.ev_mean[:, col]).all()
        assert np.isfinite(t.d2c_bm5[:, col]).all()
        assert (t.code[:, col] == CODE_MATCH).all()
