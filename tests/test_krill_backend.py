"""Tests for baleen.eventalign._krill_backend.

krill itself is not needed: a fake aligner that follows krill's output
contract (per-read dicts with ``position`` = 0-based centre index into the
read's own sequence, ``start_idx``/``end_idx`` into the raw signal, RNA
signal running 3'→5') exercises the projection, ordering, normalisation and
error handling.  One test at the end runs the real krill when installed.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest

from baleen.eventalign import _krill_backend as kb
from baleen.eventalign._chemistry import (
    chemistry_from_sampling_rate,
    detect_chemistry,
)

pyslow5 = pytest.importorskip("pyslow5")
pysam = importlib.import_module("pysam")

W = 6  # samples per base in the fake signal
DIG, OFF, RNG = 8192.0, 10.0, 1400.0


class FakeAligner:
    """Mimics ``krill.Aligner.align`` for tests.

    One event of ``W`` samples per read base; the signal runs from the last
    base to the first (direct RNA).  Optional knobs reproduce krill
    behaviours: failed reads, invalid reads that make the call raise,
    extra 'E' (stay) events, and 'K'/'B' rows.
    """

    def __init__(self, scale: float = 2.0, shift: float = 1.0, half: int = 2,
                 fail: Optional[set[str]] = None, invalid: Optional[set[str]] = None,
                 stay_at: Optional[dict[str, int]] = None, bad_rows: Optional[dict[str, int]] = None) -> None:
        self.scale, self.shift, self.half = scale, shift, half
        self.fail = fail or set()
        self.invalid = invalid or set()
        self.stay_at = stay_at or {}
        self.bad_rows = bad_rows or {}
        self.calls: list[int] = []

    def align(self, reads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        self.calls.append(len(reads))
        for r in reads:
            if r["read_id"] in self.invalid:
                raise ValueError(f"read {r['read_id']}: invalid")
        out = []
        for idx, r in enumerate(reads):
            n = len(r["sequence"])
            base = {"read_index": idx, "label": r["label"], "scale": self.scale, "shift": self.shift, "var": 1.0}
            if r["read_id"] in self.fail:
                out.append({**base, "status": 2, "position": np.zeros(0, np.int32),
                            "start_idx": np.zeros(0, np.int64), "end_idx": np.zeros(0, np.int64),
                            "hmm_state": []})
                continue
            pos, start, end, state = [], [], [], []
            for p in range(self.half, n - self.half):
                s = (n - 1 - p) * W
                if self.stay_at.get(r["read_id"]) == p:
                    # Two events for one base: second half first in the list.
                    pos += [p, p]; start += [s + W // 2, s]; end += [s + W, s + W // 2]; state += ["E", "M"]
                else:
                    pos.append(p); start.append(s); end.append(s + W); state.append("M")
            if r["read_id"] in self.bad_rows:
                p = self.bad_rows[r["read_id"]]
                for i, q in enumerate(pos):
                    if q == p:
                        state[i] = "B"
            out.append({**base, "status": 0, "position": np.array(pos, np.int32),
                        "start_idx": np.array(start, np.int64), "end_idx": np.array(end, np.int64),
                        "hmm_state": state})
        return out


def _write_blow5(path: Path, signals: dict[str, np.ndarray], rate: float = 3012.0) -> Path:
    writer = pyslow5.Open(str(path), "w")
    writer.write_header({k: "x" for k in writer.get_empty_header()})
    for name, sig in signals.items():
        rec = writer.get_empty_record()
        rec.update(read_id=name, read_group=0, digitisation=DIG, offset=OFF, range=RNG,
                   sampling_rate=rate, len_raw_signal=len(sig), signal=sig.astype(np.int16))
        writer.write_record(rec)
    writer.close()
    return path


def _header(length: int = 80) -> Any:
    return pysam.AlignmentHeader.from_dict({"SQ": [{"SN": "ctg", "LN": length}]})


def _read(name: str, seq: str, start: int, cigar: str, flag: int = 0, header: Any = None) -> Any:
    a = pysam.AlignedSegment(header or _header())
    a.query_name = name
    a.query_sequence = seq
    a.flag = flag
    a.reference_id = 0
    a.reference_start = start
    a.mapping_quality = 60
    a.cigarstring = cigar
    return a


REF = "ACGTTGCAAGCTTAGCCATGGTACCGATCGTAGCTAGGCTAACGTTGCAAGCTTAGCCATGGTACCGATCGTAGCTAGGC"


def _signal_for(seq: str) -> np.ndarray:
    # distinct values per base so concatenation order is checkable
    return np.arange(len(seq) * W, dtype=np.int16) + 100


def _run(tmp_path: Path, reads: list[Any], aligner: FakeAligner, signals: Optional[dict[str, np.ndarray]] = None,
         batch_size: int = 96, chemistry: str = "rna002") -> dict[int, Any]:
    if signals is None:
        signals = {r.query_name: _signal_for(r.query_sequence) for r in reads if r.query_sequence}
    blow5 = _write_blow5(tmp_path / "s.blow5", signals)
    return kb.extract_contig_signals_krill(reads, "ctg", REF, blow5, chemistry=chemistry,
                                           batch_size=batch_size, aligner=aligner)


def _norm(raw: np.ndarray, aligner: FakeAligner) -> np.ndarray:
    return ((raw.astype(np.float64) + OFF) * RNG / DIG - aligner.shift) / aligner.scale


class TestProjection:
    def test_full_match_keys_kmers_and_values(self, tmp_path: Path) -> None:
        seq = REF[10:30]
        al = FakeAligner()
        out = _run(tmp_path, [_read("r1", seq, 10, "20M")], al)
        # centres 2..17 of the read -> ref 12..27 (0-based) -> keys 13..28
        assert sorted(out) == list(range(13, 29))
        ps = out[13]
        assert ps.reference_kmer == REF[10:15] and ps.position == 13 and ps.read_names == ["r1"]
        raw = _signal_for(seq)
        s = (len(seq) - 1 - 2) * W
        np.testing.assert_allclose(ps.read_signals["r1"], _norm(raw[s:s + W], al), rtol=1e-6)
        assert ps.read_signals["r1"].dtype == np.float32

    def test_soft_clip_bases_are_dropped(self, tmp_path: Path) -> None:
        seq = "TT" + REF[10:28]
        out = _run(tmp_path, [_read("r1", seq, 10, "2S18M")], FakeAligner())
        # query 2 -> ref 10; centres need ref >= 2 and the read's centres start at query 2
        assert min(out) == 11 and max(out) == 26

    def test_insertion_and_deletion(self, tmp_path: Path) -> None:
        # 6M 1I 6M 2D 7M starting at ref 20
        seq = REF[20:26] + "A" + REF[26:32] + REF[34:41]
        out = _run(tmp_path, [_read("r1", seq, 20, "6M1I6M2D7M")], FakeAligner())
        assert 33 not in out and 34 not in out  # deleted ref bases 32,33 (0-based)
        assert {31, 32, 35, 36} <= set(out)
        # the inserted base (query 6) has no reference position: nothing keyed for it
        assert len(out) == len(seq) - 2 * 2 - 1

    def test_skipped_records(self, tmp_path: Path) -> None:
        reads = [
            _read("rev", REF[10:30], 10, "20M", flag=16),
            _read("hard", REF[10:30], 10, "3H20M"),
            _read("nbase", REF[10:20] + "N" + REF[21:30], 10, "20M"),
            _read("short", REF[10:13], 10, "3M"),
            _read("ok", REF[40:60], 40, "20M"),
        ]
        out = _run(tmp_path, reads, FakeAligner())
        names = {n for ps in out.values() for n in ps.read_names}
        assert names == {"ok"}

    def test_contig_ends_excluded(self, tmp_path: Path) -> None:
        seq = REF[:12]
        al = FakeAligner(half=0)  # fake emits events for every base, incl. the read ends
        out = _run(tmp_path, [_read("r1", seq, 0, "12M")], al)
        # a 5-mer centre needs 2 reference bases on each side
        assert min(out) == 3

    def test_rna004_uses_9mers(self, tmp_path: Path) -> None:
        seq = REF[10:40]
        out = _run(tmp_path, [_read("r1", seq, 10, "30M")], FakeAligner(half=4), chemistry="rna004")
        assert all(len(ps.reference_kmer) == 9 for ps in out.values())
        assert min(out) == 15


class TestOrderingAndFilters:
    def test_multiple_events_concatenated_in_acquisition_order(self, tmp_path: Path) -> None:
        seq = REF[10:30]
        al = FakeAligner(stay_at={"r1": 5})
        out = _run(tmp_path, [_read("r1", seq, 10, "20M")], al)
        raw = _signal_for(seq)
        s = (len(seq) - 1 - 5) * W
        np.testing.assert_allclose(out[16].read_signals["r1"], _norm(raw[s:s + W], al), rtol=1e-6)

    def test_bad_rows_are_dropped(self, tmp_path: Path) -> None:
        out = _run(tmp_path, [_read("r1", REF[10:30], 10, "20M")], FakeAligner(bad_rows={"r1": 5}))
        assert 16 not in out and 17 in out

    def test_read_order_follows_input(self, tmp_path: Path) -> None:
        reads = [_read(f"r{i}", REF[10:30], 10, "20M") for i in (3, 1, 2)]
        out = _run(tmp_path, reads, FakeAligner())
        assert out[20].read_names == ["r3", "r1", "r2"]


class TestErrors:
    def test_failed_status_skipped(self, tmp_path: Path) -> None:
        reads = [_read("bad", REF[10:30], 10, "20M"), _read("good", REF[10:30], 10, "20M")]
        out = _run(tmp_path, reads, FakeAligner(fail={"bad"}))
        assert out[20].read_names == ["good"]

    def test_invalid_read_is_isolated_by_bisection(self, tmp_path: Path) -> None:
        reads = [_read(f"r{i}", REF[10:30], 10, "20M") for i in range(5)]
        al = FakeAligner(invalid={"r3"})
        out = _run(tmp_path, reads, al)
        assert out[20].read_names == ["r0", "r1", "r2", "r4"]

    def test_missing_signal_skipped(self, tmp_path: Path) -> None:
        reads = [_read("has", REF[10:30], 10, "20M"), _read("none", REF[10:30], 10, "20M")]
        out = _run(tmp_path, reads, FakeAligner(), signals={"has": _signal_for(REF[10:30])})
        assert out[20].read_names == ["has"]

    def test_batch_size_invariance(self, tmp_path: Path) -> None:
        reads = [_read(f"r{i}", REF[5 + i:35 + i], 5 + i, "30M") for i in range(7)]
        a = _run(tmp_path, reads, FakeAligner(), batch_size=2)
        b = _run(tmp_path, reads, FakeAligner(), batch_size=100)
        assert sorted(a) == sorted(b)
        for p in a:
            assert a[p].read_names == b[p].read_names
            for n in a[p].read_names:
                np.testing.assert_array_equal(a[p].read_signals[n], b[p].read_signals[n])

    def test_unknown_chemistry(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="chemistry"):
            kb.extract_contig_signals_krill([], "ctg", REF, tmp_path / "x.blow5", chemistry="dna")


class TestCheckKrill:
    def test_missing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from importlib import metadata

        def _nf(name: str) -> str:
            raise metadata.PackageNotFoundError(name)

        monkeypatch.setattr(metadata, "version", _nf)
        with pytest.raises(RuntimeError, match="not installed"):
            kb.check_krill()

    def test_wrong_package(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import sys
        import types
        from importlib import metadata

        monkeypatch.setattr(metadata, "version", lambda name: "9.9.9")
        monkeypatch.setitem(sys.modules, "krill", types.ModuleType("krill"))
        with pytest.raises(RuntimeError, match="not the nanopore aligner"):
            kb.check_krill()

    def test_version_bounds(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import sys
        import types
        from importlib import metadata

        fake = types.ModuleType("krill")
        fake.Aligner = object  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "krill", fake)
        for too_old in ("0.1.7", "0.1.9"):          # DTW needs 0.1.10
            monkeypatch.setattr(metadata, "version", lambda name, v=too_old: v)
            with pytest.raises(RuntimeError, match="not supported"):
                kb.check_krill()
        monkeypatch.setattr(metadata, "version", lambda name: "0.2.0")
        with pytest.raises(RuntimeError, match="not supported"):
            kb.check_krill()
        monkeypatch.setattr(metadata, "version", lambda name: "0.1.10+cu122")
        assert kb.check_krill() == "0.1.10+cu122"


class TestChemistry:
    def test_rate_bands(self) -> None:
        assert chemistry_from_sampling_rate(3012.0) == "rna002"
        assert chemistry_from_sampling_rate(4000.0) == "rna004"
        with pytest.raises(ValueError):
            chemistry_from_sampling_rate(5000.0 * 2)

    def test_detect_and_mismatch(self, tmp_path: Path) -> None:
        a = _write_blow5(tmp_path / "a.blow5", {"r": np.zeros(10, np.int16)}, rate=3012.0)
        b = _write_blow5(tmp_path / "b.blow5", {"r": np.zeros(10, np.int16)}, rate=4000.0)
        assert detect_chemistry([a, a]) == "rna002"
        with pytest.raises(ValueError, match="different chemistries"):
            detect_chemistry([a, b])


def test_real_krill_smoke(tmp_path: Path) -> None:
    """With the real krill installed, a synthetic read aligns end to end."""
    try:
        kb.check_krill()
    except RuntimeError:
        pytest.skip("krill not installed")
    krill = importlib.import_module("krill")
    seq = REF[5:75]
    rng = np.random.default_rng(0)
    raw = (rng.normal(0, 30, len(seq) * 12) + 700).astype(np.int16)
    blow5 = _write_blow5(tmp_path / "s.blow5", {"r1": raw})
    aligner = krill.Aligner(pore="rna002", use_gpu=False, hmm_confidence=False, num_thread=1)
    out = kb.extract_contig_signals_krill([_read("r1", seq, 5, f"{len(seq)}M")], "ctg", REF, blow5,
                                          chemistry="rna002", aligner=aligner)
    for ps in out.values():
        assert ps.reference_kmer == REF[ps.position - 3:ps.position + 2]
        assert np.all(np.isfinite(ps.read_signals["r1"]))


class TestStreamingPipelineWithKrill:
    """run_pipeline_streaming end to end on synthetic files with the fake aligner."""

    def _make_inputs(self, tmp_path: Path, n_reads: int = 6, contigs: tuple[str, ...] = ("ctg",)) -> dict[str, Path]:
        """Synthetic native / IVT inputs; every contig has the same sequence and ``n_reads`` reads."""
        ref = tmp_path / "ref.fa"
        ref.write_text("".join(f">{c}\n{REF}\n" for c in contigs))
        header = {"HD": {"VN": "1.0", "SO": "coordinate"}, "SQ": [{"SN": c, "LN": len(REF)} for c in contigs]}
        paths: dict[str, Path] = {"ref": ref}
        rng = np.random.default_rng(1)
        for cond in ("native", "ivt"):
            # read name -> (contig index, start, sequence); single-contig names stay "<cond><i>"
            seqs = {(f"{cond}{i}" if len(contigs) == 1 else f"{cond}_{c}_{i}"): (ci, 5 + i, REF[5 + i:65 + i])
                    for ci, c in enumerate(contigs) for i in range(n_reads)}
            bam = tmp_path / f"{cond}.bam"
            with pysam.AlignmentFile(str(bam), "wb", header=header) as out:
                for name, (ci, start, seq) in sorted(seqs.items(), key=lambda kv: kv[1][:2]):
                    a = pysam.AlignedSegment(out.header)
                    a.query_name, a.query_sequence, a.flag = name, seq, 0
                    a.reference_id, a.reference_start, a.mapping_quality = ci, start, 60
                    a.cigarstring = f"{len(seq)}M"
                    a.query_qualities = pysam.qualitystring_to_array("I" * len(seq))
                    out.write(a)
            pysam.index(str(bam))
            shift = 15 if cond == "native" else 0
            sigs = {n: (rng.normal(500 + shift, 20, len(s) * W)).astype(np.int16) for n, (_, _start, s) in seqs.items()}
            paths[f"{cond}_bam"] = bam
            paths[f"{cond}_blow5"] = _write_blow5(tmp_path / f"{cond}.blow5", sigs)
        return paths

    def test_runs_without_fastq(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from baleen.eventalign import _pipeline

        monkeypatch.setattr(kb, "check_krill", lambda: "0.1.8")
        monkeypatch.setattr(kb, "_get_aligner", lambda chemistry, num_thread: FakeAligner())
        p = self._make_inputs(tmp_path)
        out_dir = tmp_path / "out"
        outputs, meta = _pipeline.run_pipeline_streaming(
            p["native_bam"], None, p["native_blow5"], p["ivt_bam"], None, p["ivt_blow5"], p["ref"],
            output_dir=out_dir, min_depth=1, min_mapq=0, use_cuda=False, threads=1,
            write_bam=False, padding=1, signal_backend="krill",
        )
        assert meta.signal_backend == "krill" and meta.chemistry == "rna002"
        assert meta.backend_version == "0.1.8"
        assert outputs["n_total_sites"] > 0
        rows = Path(outputs["site_tsv"]).read_text().splitlines()
        assert rows[0].startswith("contig\tposition\tkmer")
        kmers = {r.split("\t")[1]: r.split("\t")[2] for r in rows[1:]}
        for pos, kmer in kmers.items():
            assert kmer == REF[int(pos) - 3:int(pos) + 2]
        fp = (out_dir / "per_contig" / ".run_params.json")
        assert not fp.exists() or '"signal_backend": "krill"' in fp.read_text()

    def test_argument_validation(self, tmp_path: Path) -> None:
        from baleen.eventalign import _pipeline

        args = (tmp_path / "n.bam", None, tmp_path / "n.blow5", tmp_path / "i.bam", None,
                tmp_path / "i.blow5", tmp_path / "r.fa")
        with pytest.raises(ValueError, match="signal_backend"):
            _pipeline.run_pipeline_streaming(*args, signal_backend="nanopolish")
        with pytest.raises(ValueError, match="needs native_fastq"):
            _pipeline.run_pipeline_streaming(*args, signal_backend="f5c")
        with pytest.raises(ValueError, match="kmer_model"):
            _pipeline.run_pipeline_streaming(*args, signal_backend="krill", kmer_model="x.model")
        with pytest.raises(ValueError, match="chemistry"):
            _pipeline.run_pipeline_streaming(*args, signal_backend="krill", chemistry="r9")


class TestBackendInputHandling:
    def test_krill_ignores_supplied_fastq(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from baleen.eventalign import _pipeline, _read_ids

        seen: list[Any] = []
        real = _read_ids.compute_condition_intersection

        def spy(**kwargs: Any) -> set[str]:
            seen.append(kwargs["fastq"])
            return real(**kwargs)

        monkeypatch.setattr(_read_ids, "compute_condition_intersection", spy)
        monkeypatch.setattr(kb, "check_krill", lambda: "0.1.8")
        monkeypatch.setattr(kb, "_get_aligner", lambda chemistry, num_thread: FakeAligner())
        p = TestStreamingPipelineWithKrill()._make_inputs(tmp_path)
        stale_fq = tmp_path / "stale.fq"
        stale_fq.write_text("@not_a_read\nACGT\n+\nIIII\n")  # would empty the intersection
        outputs, _ = _pipeline.run_pipeline_streaming(
            p["native_bam"], stale_fq, p["native_blow5"], p["ivt_bam"], stale_fq, p["ivt_blow5"], p["ref"],
            output_dir=tmp_path / "out", min_depth=1, min_mapq=0, use_cuda=False, threads=1,
            write_bam=False, signal_backend="krill",
        )
        assert seen == [None, None]
        assert outputs["n_total_sites"] > 0

    def test_f5c_gets_pore_for_rna004(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from baleen.eventalign import _f5c, _pipeline

        class _Stop(Exception):
            pass

        calls: list[Any] = []

        def fake_worker(**kwargs: Any) -> Any:
            calls.append(kwargs["extra_f5c_args"])
            raise _Stop  # the contig fails: the run ends with ContigFailuresError

        monkeypatch.setattr(_f5c, "check_f5c", lambda: "1.6")
        monkeypatch.setattr(_f5c, "index_fastq_blow5", lambda fq, b5: None)
        monkeypatch.setattr(_f5c, "index_blow5", lambda b5: None)
        monkeypatch.setattr(_pipeline, "_process_contig_streaming", fake_worker)
        p = TestStreamingPipelineWithKrill()._make_inputs(tmp_path)
        fq = tmp_path / "x.fq"
        fq.write_text("")
        with pytest.raises(_pipeline.ContigFailuresError):
            _pipeline.run_pipeline_streaming(
                p["native_bam"], fq, p["native_blow5"], p["ivt_bam"], fq, p["ivt_blow5"], p["ref"],
                output_dir=tmp_path / "out", min_depth=1, min_mapq=0, use_cuda=False, threads=1,
                write_bam=False, signal_backend="f5c", chemistry="rna004", read_intersection=False,
            )
        assert calls and calls[0][-2:] == ["--pore", "rna004"]

        # An explicit pore (either spelling) is respected.
        calls.clear()
        with pytest.raises(_pipeline.ContigFailuresError):
            _pipeline.run_pipeline_streaming(
                p["native_bam"], fq, p["native_blow5"], p["ivt_bam"], fq, p["ivt_blow5"], p["ref"],
                output_dir=tmp_path / "out2", min_depth=1, min_mapq=0, use_cuda=False, threads=1,
                write_bam=False, signal_backend="f5c", chemistry="rna004", read_intersection=False,
                extra_f5c_args=["--pore=r9"],
            )
        assert calls[0] == ["--pore=r9"]

        # DNA mode skips direct-RNA chemistry detection entirely.
        calls.clear()
        with pytest.raises(_pipeline.ContigFailuresError) as err:
            _pipeline.run_pipeline_streaming(
                p["native_bam"], fq, p["native_blow5"], p["ivt_bam"], fq, p["ivt_blow5"], p["ref"],
                output_dir=tmp_path / "out3", min_depth=1, min_mapq=0, use_cuda=False, threads=1,
                write_bam=False, signal_backend="f5c", rna=False, read_intersection=False,
            )
        assert err.value.metadata.chemistry is None and calls[0] in (None, [])
