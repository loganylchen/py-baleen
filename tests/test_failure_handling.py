"""What happens when part of a run fails: GPU DTW errors, a contig that raises, a worker process that dies."""

from __future__ import annotations

from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from baleen.eventalign import _pipeline

pytest.importorskip("pyslow5")
from tests.test_krill_backend import FakeAligner, TestStreamingPipelineWithKrill  # noqa: E402

CONTIGS = ("c1", "c2", "c3", "c4")


# ----------------------------------------------------------------------------- DTW retry
class TestDtwRetry:
    @pytest.fixture
    def gpu(self, monkeypatch):
        """Pretend a GPU backend is present; record the calls (the health probe separately)."""
        state = {"calls": [], "probes": 0, "fail": lambda sigs, n_call: False, "probe_fails": False}
        monkeypatch.setattr(_pipeline._dtw, "is_available", lambda: True)

        def dtw(position_signals, **kw):
            if len(position_signals) == 1 and [len(x) for x in position_signals[0]] == [3, 2]:   # _gpu_dtw_works
                state["probes"] += 1
                if state["probe_fails"]:
                    raise RuntimeError("CUDA multi-position DTW failed")
                return [np.zeros((2, 2))]
            state["calls"].append(len(position_signals))
            if state["fail"](position_signals, len(state["calls"])):
                raise RuntimeError("CUDA multi-position DTW failed")
            return [np.full((len(s), len(s)), float(len(s[0]))) for s in position_signals]

        monkeypatch.setattr(_pipeline._dtw, "dtw_multi_position_pairwise", dtw)
        return state

    @staticmethod
    def _signals(n_pos: int) -> list:
        # the fake DTW returns the length of the first signal, so the order of the results can be checked
        return [[np.zeros(p + 5, np.float32), np.zeros(4, np.float32)] for p in range(n_pos)]

    def _run(self, signals, use_cuda=None):
        return _pipeline._dtw_with_retry(signals, use_cuda=use_cuda, num_cuda_streams=1, cuda_device=0)

    def test_transient_error_is_retried(self, gpu) -> None:
        gpu["fail"] = lambda sigs, n_call: n_call == 1
        out = self._run(self._signals(4))
        assert [m[0, 0] for m in out] == [5.0, 6.0, 7.0, 8.0]
        assert gpu["calls"] == [4, 4] and gpu["probes"] == 0

    def test_size_dependent_error_is_solved_by_splitting(self, gpu) -> None:
        gpu["fail"] = lambda sigs, n_call: len(sigs) > 2          # e.g. not enough GPU memory for the chunk
        out = self._run(self._signals(8))
        assert [m[0, 0] for m in out] == [float(i) for i in range(5, 13)]   # order preserved
        assert gpu["calls"] == [8, 8, 4, 4, 2, 2, 4, 4, 2, 2]

    def test_persistent_error_raises_the_gpu_error(self, gpu) -> None:
        gpu["fail"] = lambda sigs, n_call: True                  # this input keeps failing; the device itself works
        with pytest.raises(RuntimeError, match="DTW failed") as err:
            self._run(self._signals(64))
        assert not isinstance(err.value, _pipeline.GpuUnusableError)
        # bounded work: two tries per level down to depth 3, then one health probe
        assert len(gpu["calls"]) == 2 * (_pipeline._MAX_DTW_SPLIT_DEPTH + 1) and gpu["probes"] == 1

    def test_unusable_gpu_is_told_apart(self, gpu) -> None:
        gpu["fail"] = lambda sigs, n_call: True
        gpu["probe_fails"] = True                                # even a trivial call fails: the context is gone
        with pytest.raises(_pipeline.GpuUnusableError, match="trivial input"):
            self._run(self._signals(4))

    def test_cpu_errors_and_bad_input_are_not_retried(self, gpu, monkeypatch) -> None:
        gpu["fail"] = lambda sigs, n_call: True
        with pytest.raises(RuntimeError):
            self._run(self._signals(4), use_cuda=False)
        assert gpu["calls"] == [4] and gpu["probes"] == 0

        def bad(position_signals, **kw):
            raise ValueError("All signals must be non-empty")

        monkeypatch.setattr(_pipeline._dtw, "dtw_multi_position_pairwise", bad)
        with pytest.raises(ValueError):
            self._run(self._signals(4))


# ----------------------------------------------------------------------------- pipeline
@pytest.fixture
def run(tmp_path, monkeypatch):
    """A 4-contig run with the fake aligner; returns (call, out_dir, processed contigs, bad set)."""
    from baleen.eventalign import _krill_backend as kb

    monkeypatch.setattr(kb, "check_krill", lambda: "0.1.8")
    monkeypatch.setattr(kb, "_get_aligner", lambda chemistry, num_thread: FakeAligner())
    p = TestStreamingPipelineWithKrill()._make_inputs(tmp_path, n_reads=8, contigs=CONTIGS)
    out_dir = tmp_path / "out"
    processed: list[str] = []
    bad: set[str] = set()
    real = _pipeline._process_contig_streaming

    def worker(**kw: Any) -> Any:
        processed.append(kw["contig"])
        if kw["contig"] in bad:
            raise RuntimeError("CUDA multi-position DTW failed")
        return real(**kw)

    monkeypatch.setattr(_pipeline, "_process_contig_streaming", worker)

    def call(**extra: Any) -> Any:
        kwargs = dict(output_dir=out_dir, min_depth=1, min_mapq=0, use_cuda=False, threads=1, write_bam=False,
                      signal_backend="krill", read_model="integrated")
        kwargs.update(extra)
        return _pipeline.run_pipeline_streaming(p["native_bam"], None, p["native_blow5"], p["ivt_bam"], None,
                                                p["ivt_blow5"], p["ref"], **kwargs)

    return call, out_dir, processed, bad


def _contigs_in(tsv: Path) -> list[str]:
    return sorted({line.split("\t")[0] for line in tsv.read_text().splitlines()[1:]})


def test_failed_contig_is_reported_and_resume_completes_the_run(run) -> None:
    call, out_dir, processed, bad = run
    bad.add("c2")
    with pytest.raises(_pipeline.ContigFailuresError, match="1 of 4 contig") as err:
        call()
    assert err.value.failed == ["c2"]
    assert err.value.output_paths["site_tsv"] == out_dir / "site_results.tsv"
    # partial outputs, the list of failures, and the per-contig files for resume
    assert _contigs_in(out_dir / "site_results.tsv") == ["c1", "c3", "c4"]
    assert (out_dir / _pipeline.FAILED_CONTIGS_FILENAME).read_text() == "c2\n"
    assert (out_dir / "per_contig" / "c1.raw.tsv").exists() and not (out_dir / "per_contig" / "c2.raw.tsv").exists()

    bad.clear(); processed.clear()
    outputs, _meta = call(resume=True)
    assert processed == ["c2"]                                  # only the failed contig is recomputed
    assert _contigs_in(out_dir / "site_results.tsv") == list(CONTIGS)
    assert not (out_dir / _pipeline.FAILED_CONTIGS_FILENAME).exists()
    assert outputs["per_contig_dir"] is None and not (out_dir / "per_contig").exists()

    # same table as a run without any failure
    processed.clear()
    call(output_dir=out_dir.with_name("clean"))
    assert (out_dir / "site_results.tsv").read_text() == (out_dir.with_name("clean") / "site_results.tsv").read_text()


class FakePool:
    """Stand-in for ProcessPoolExecutor that runs tasks in-process.

    A contig listed in ``crashes`` "kills its worker" that many times: its
    marker file stays (it was in progress), and the pool is broken for
    everything submitted after it.  The next ``collateral`` submissions were
    in progress in other workers (marker), the remaining ones were queued."""

    crashes: dict[str, int] = {}
    collateral = 0
    leave_marker = True
    refuse_after = None   # after this many more submissions to a broken pool, submit() itself raises
    pools: list[tuple[int, list[str]]] = []

    def __init__(self, max_workers: int, mp_context: Any = None) -> None:
        self.broken, self.in_progress, self.accepted = False, 0, 0
        FakePool.pools.append((max_workers, []))

    def __enter__(self) -> "FakePool":
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def submit(self, fn: Any, **kw: Any) -> Future:
        contig = kw["contig"]
        FakePool.pools[-1][1].append(contig)
        fut: Future = Future()
        marker = _pipeline._running_marker(kw["per_contig_dir"], contig)
        if self.broken:
            if FakePool.refuse_after is not None:
                if self.accepted >= FakePool.refuse_after:
                    FakePool.pools[-1][1].pop()
                    raise BrokenProcessPool("cannot submit to a broken pool")
                self.accepted += 1
            if self.in_progress > 0:
                self.in_progress -= 1
                marker.parent.mkdir(parents=True, exist_ok=True); marker.touch()
            fut.set_exception(BrokenProcessPool("a worker died"))
        elif FakePool.crashes.get(contig, 0) > 0:
            FakePool.crashes[contig] -= 1
            self.broken, self.in_progress = True, FakePool.collateral
            if FakePool.leave_marker:
                marker.parent.mkdir(parents=True, exist_ok=True); marker.touch()
            fut.set_exception(BrokenProcessPool("a worker died"))
        else:
            try:
                fut.set_result(fn(**kw))
            except Exception as exc:  # a Python error in the worker
                fut.set_exception(exc)
        return fut


@pytest.fixture
def pool(monkeypatch):
    FakePool.crashes, FakePool.collateral, FakePool.leave_marker, FakePool.pools = {}, 0, True, []
    FakePool.refuse_after = None
    monkeypatch.setattr(_pipeline, "ProcessPoolExecutor", FakePool)
    return FakePool


def test_pool_is_rebuilt_after_a_worker_died_once(run, pool) -> None:
    call, out_dir, processed, _bad = run
    pool.crashes, pool.collateral = {"c2": 1}, 1                # c3 was running in the other worker
    outputs, _meta = call(threads=2)
    assert _contigs_in(out_dir / "site_results.tsv") == list(CONTIGS)
    assert not (out_dir / _pipeline.FAILED_CONTIGS_FILENAME).exists()
    # first pool: everything; then the two contigs that were in progress, each alone; then the queued one
    assert pool.pools == [(2, ["c1", "c2", "c3", "c4"]), (1, ["c2"]), (1, ["c3"]), (2, ["c4"])]
    assert sorted(processed) == list(CONTIGS)                   # nothing is computed twice
    assert not (out_dir / "per_contig").exists()
    assert (outputs["n_pool_restarts"], outputs["n_dtw_recoveries"]) == (1, 0)


def test_recovered_gpu_errors_are_reported(run, monkeypatch, caplog) -> None:
    call, out_dir, _processed, _bad = run
    real = _pipeline._dtw.dtw_multi_position_pairwise
    state = {"n": 0}

    def flaky(position_signals, **kw):
        state["n"] += 1
        if state["n"] in (1, 4):                                # two calls fail once each
            raise RuntimeError("CUDA multi-position DTW failed")
        return real(position_signals, **{**kw, "use_cuda": False})

    monkeypatch.setattr(_pipeline._dtw, "is_available", lambda: True)
    monkeypatch.setattr(_pipeline._dtw, "dtw_multi_position_pairwise", flaky)
    with caplog.at_level("WARNING", logger="baleen.eventalign._pipeline"):
        outputs, _meta = call(use_cuda=None)
    assert outputs["n_dtw_recoveries"] == 2 and outputs["n_pool_restarts"] == 0
    assert _contigs_in(out_dir / "site_results.tsv") == list(CONTIGS)
    assert any("Recovered during this run: 2 GPU DTW error(s)" in r.message and "results are complete" in r.message
               for r in caplog.records)


def test_contig_that_keeps_killing_its_worker_is_given_up(run, pool) -> None:
    call, out_dir, _processed, _bad = run
    pool.crashes, pool.collateral = {"c2": 99}, 1
    with pytest.raises(_pipeline.ContigFailuresError) as err:
        call(threads=2)
    assert err.value.failed == ["c2"]
    assert _contigs_in(out_dir / "site_results.tsv") == ["c1", "c3", "c4"]
    assert (out_dir / _pipeline.FAILED_CONTIGS_FILENAME).read_text() == "c2\n"
    assert not (out_dir / "per_contig" / _pipeline._RUNNING_DIRNAME).exists()
    assert pool.pools == [(2, ["c1", "c2", "c3", "c4"]), (1, ["c2"]), (1, ["c3"]), (2, ["c4"])]


def test_pool_that_keeps_breaking_stops_after_a_few_restarts(run, pool, monkeypatch) -> None:
    call, out_dir, _processed, _bad = run
    monkeypatch.setattr(_pipeline, "_MAX_POOL_RESTARTS", 2)
    pool.crashes, pool.leave_marker = {"c2": 99}, False         # no marker: the culprit cannot be told apart
    with pytest.raises(_pipeline.ContigFailuresError) as err:
        call(threads=2)
    assert sorted(err.value.failed) == ["c2", "c3", "c4"]
    assert _contigs_in(out_dir / "site_results.tsv") == ["c1"]
    assert len(pool.pools) == 3                                 # the first attempt and two restarts


def test_worker_death_noticed_while_submitting(run, pool) -> None:
    """submit() raises on a pool that is already broken: the contigs not yet submitted are not lost."""
    call, out_dir, processed, _bad = run
    pool.crashes, pool.refuse_after = {"c2": 1}, 0              # c3 and c4 cannot even be submitted
    outputs, _meta = call(threads=2)
    assert _contigs_in(out_dir / "site_results.tsv") == list(CONTIGS)
    assert pool.pools == [(2, ["c1", "c2"]), (1, ["c2"]), (2, ["c3", "c4"])]
    assert sorted(processed) == list(CONTIGS) and outputs["n_pool_restarts"] == 1


class _WorkerExit(BaseException):
    """Stands in for os._exit in the tests below."""


def test_worker_with_unusable_gpu_ends_its_process_and_keeps_the_marker(tmp_path, monkeypatch) -> None:
    """Only a new process gets a new CUDA context: the worker must die, so that the pool is rebuilt
    and the contig (marker still present) is run again in a fresh process."""
    def boom(**kw: Any) -> Any:
        raise _pipeline.GpuUnusableError("GPU DTW fails in this process even for a trivial input")

    def fake_exit(code: int) -> None:
        raise _WorkerExit(code)

    monkeypatch.setattr(_pipeline, "_process_contig_streaming", boom)
    monkeypatch.setattr(_pipeline.os, "_exit", fake_exit)
    with pytest.raises(_WorkerExit) as err:
        _pipeline._run_contig_worker(per_contig_dir=tmp_path, contig="c7")
    assert err.value.args == (_pipeline._EXIT_GPU_UNUSABLE,)
    assert _pipeline._running_marker(tmp_path, "c7").exists()

    # any other error is an ordinary contig failure: raised, marker removed
    monkeypatch.setattr(_pipeline, "_process_contig_streaming", lambda **kw: (_ for _ in ()).throw(ValueError("bad contig")))
    with pytest.raises(ValueError):
        _pipeline._run_contig_worker(per_contig_dir=tmp_path, contig="c8")
    assert not _pipeline._running_marker(tmp_path, "c8").exists()


def test_single_process_run_stops_when_the_gpu_is_unusable(run, monkeypatch) -> None:
    call, out_dir, processed, _bad = run
    real = _pipeline._process_contig_streaming

    def worker(**kw: Any) -> Any:
        if kw["contig"] == "c2":
            raise _pipeline.GpuUnusableError("GPU DTW fails in this process even for a trivial input")
        return real(**kw)

    monkeypatch.setattr(_pipeline, "_process_contig_streaming", worker)
    with pytest.raises(_pipeline.ContigFailuresError) as err:
        call()
    assert err.value.failed == ["c2", "c3", "c4"]               # nothing after c2 is attempted
    assert processed == ["c1"] and _contigs_in(out_dir / "site_results.tsv") == ["c1"]
