"""Tests for the single-molecule model, site statistics and calibration."""

from __future__ import annotations

import json
import time

import numpy as np
import pytest
from scipy.stats import kstest

from baleen.eventalign._calibration import (
    Calibration,
    _non_increasing,
    apply_calibration,
    benjamini_hochberg,
    fit_calibration,
)
from baleen.eventalign._features import CODE_DELETION, CODE_MATCH, CODE_MISMATCH, ReadFeatureTable
from baleen.eventalign._single_molecule import fit_site, normalise_features, score_contig
from baleen.eventalign._site_stats import g_test_onesided, mwu_z, site_statistics, z_from_p
from tests._reference import mixture_prototype as proto


def _synthetic_table(
    n_nat: int = 80, n_ctl: int = 80, n_cols: int = 21, site: int = 11, pi: float = 0.5,
    shift: float = 1.5, err_boost: float = 0.25, seed: int = 0, odd_quals: bool = True,
) -> tuple[ReadFeatureTable, np.ndarray]:
    """Reads x positions with a modification at ``site`` in a fraction ``pi`` of native reads.

    Returns the table and the per-read truth (native modified reads).
    """
    rng = np.random.default_rng(seed)
    n = n_nat + n_ctl
    is_nat = np.array([True] * n_nat + [False] * n_ctl)
    truth = is_nat & (rng.random(n) < pi)
    base = rng.normal(0, 1, n_cols)  # k-mer levels
    mean = base[None, :] + rng.normal(0, 0.5, (n, n_cols)) + rng.normal(0, 0.2, (n, 1))  # + read offset
    col = site - 1
    for d, w in zip(range(-2, 3), (0.5, 1.0, 1.0, 0.7, 0.3)):
        mean[truth, col + d] += shift * w
    d2c = np.exp(rng.normal(0, 0.3, (n, n_cols)))
    d2c[truth, col - 2:col + 3] *= 1.8
    code = np.where(rng.random((n, n_cols)) < 0.05, CODE_MISMATCH, CODE_MATCH).astype(np.int8)
    code[truth, col] = np.where(rng.random(truth.sum()) < err_boost, CODE_DELETION, code[truth, col])
    ins = (rng.random((n, n_cols)) < 0.03).astype(np.int8)
    qual = rng.integers(8, 30, (n, n_cols)).astype(np.uint8)
    if not odd_quals:
        qual[:, 0] = 255
    # a few missing cells
    miss = rng.random((n, n_cols)) < 0.03
    mean[miss] = np.nan
    table = ReadFeatureTable(
        read_names=[f"r{i}" for i in range(n)], is_native=is_nat, pos_offset=0,
        ev_mean=mean.astype(np.float32), ev_sd=np.ones((n, n_cols), np.float32),
        ev_dwell=np.full((n, n_cols), 10, np.float32), code=code, ins=ins, qual=qual,
        d2c_bm5=d2c.astype(np.float32),
    )
    return table, truth


def _auroc(y: np.ndarray, s: np.ndarray) -> float:
    from scipy.stats import rankdata

    r = rankdata(s)
    pos = y.sum()
    return float((r[y].sum() - pos * (pos + 1) / 2) / (pos * (len(y) - pos)))


class TestParityWithPrototype:
    """The production model must reproduce the benchmarked prototype's full fit."""

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_pi_llr_match(self, seed: int) -> None:
        table, _ = _synthetic_table(seed=seed)
        site = 11
        fit = fit_site(normalise_features(table), table, site)
        z = {
            "is_native": table.is_native, "ev_mean": table.ev_mean, "ev_dwell": table.ev_dwell,
            "ev_sd": table.ev_sd, "code": table.code, "ins": table.ins, "qual": table.qual,
            "d2c_bm5": table.d2c_bm5,
        }
        with np.errstate(all="ignore"):
            z = proto.normalise(z)
            blocks, rows = proto.make_blocks(z, site, 5, ("sig", "cat", "qual"), sig_use=("mean", "dtw"),
                                             w_err=1, w_sig=2)
            nat = np.where(table.is_native[rows])[0]
            ctl = np.where(~table.is_native[rows])[0]
            ref = proto.fit_mixture([b.subset(ctl) for b in blocks], [b.subset(nat) for b in blocks])
        assert fit is not None
        assert fit.n_native == len(nat) and fit.n_control == len(ctl)
        assert fit.pi == pytest.approx(ref["pi"], rel=1e-6, abs=1e-9)
        assert fit.llr == pytest.approx(max(ref["llr"], 0.0), rel=1e-6, abs=1e-6)


class TestModelBehaviour:
    @pytest.mark.parametrize("pi", [0.3, 0.5, 0.8])
    def test_recovers_stoichiometry_and_reads(self, pi: float) -> None:
        table, truth = _synthetic_table(n_nat=150, n_ctl=150, pi=pi, seed=3)
        fit = fit_site(normalise_features(table), table, 11)
        assert fit is not None
        assert abs(fit.pi - pi) < 0.1
        nat_rows = fit.rows[table.is_native[fit.rows]]
        post_nat = fit.post[table.is_native[fit.rows]]
        assert _auroc(truth[nat_rows], post_nat) > 0.9

    def test_unmodified_site_has_small_llr(self) -> None:
        table, _ = _synthetic_table(pi=0.0, seed=4)
        mod, _ = _synthetic_table(pi=0.5, seed=4)
        null_fit = fit_site(normalise_features(table), table, 11)
        mod_fit = fit_site(normalise_features(mod), mod, 11)
        assert null_fit.llr < mod_fit.llr / 5

    def test_too_few_reads(self) -> None:
        table, _ = _synthetic_table(n_nat=3, n_ctl=40)
        assert fit_site(normalise_features(table), table, 11) is None

    def test_score_contig_skips_edges_gracefully(self) -> None:
        table, _ = _synthetic_table(n_cols=15, site=8)
        fits = score_contig(table, range(1, 16))
        assert set(fits) <= set(range(1, 16)) and 8 in fits

    def test_runtime_budget(self) -> None:
        table, _ = _synthetic_table(n_nat=300, n_ctl=300, seed=5)
        norm = normalise_features(table)
        t0 = time.perf_counter()
        for p in (9, 10, 11, 12, 13):
            fit_site(norm, table, p)
        per_site = (time.perf_counter() - t0) / 5
        assert per_site < 1.0, f"{per_site:.3f} s per site"


class TestSiteStatistics:
    def test_signs_and_error_test(self) -> None:
        table, _ = _synthetic_table(pi=0.6, seed=6)
        fits = score_contig(table, [11, 4])
        st = site_statistics(table, fits, [11, 4])
        assert st[11].z_err > st[4].z_err
        assert st[11].z_dtw > 3 and st[11].z_feat > 3
        assert st[11].meanpost_diff > st[4].meanpost_diff
        assert st[11].n_sm_native == fits[11].n_native

    def test_helpers(self) -> None:
        assert mwu_z(np.array([5.0, 6, 7]), np.array([1.0, 2, 3])) > 1.5
        assert np.isnan(mwu_z(np.array([1.0]), np.array([1.0, 2])))
        assert g_test_onesided(30, 100, 5, 100) < 1e-4
        assert g_test_onesided(5, 100, 30, 100) > 0.99
        assert z_from_p(1.0) == -3.0 and z_from_p(1e-300) <= 40


class TestCalibration:
    def test_null_sites_give_uniform_pvalues(self) -> None:
        rng = np.random.default_rng(7)
        n = 3000
        llr = rng.chisquare(3, n)
        mp = rng.normal(0.02, 0.05, n)
        zf, zd, ze = (rng.normal(0, 1.2, n) for _ in range(3))
        cal = fit_calibration(llr, mp, zf, zd, ze)
        assert cal.mode == "empirical"
        out = apply_calibration(cal, llr, mp, zf, zd, ze)
        assert kstest(out["pvalue"], "uniform").pvalue > 1e-3
        assert (out["padj"] >= out["pvalue"] - 1e-12).all()
        assert np.median(out["p_site"]) < 0.2

    def test_modified_sites_rank_first(self) -> None:
        rng = np.random.default_rng(8)
        n, k = 2000, 50
        llr = rng.chisquare(3, n); llr[:k] += 80
        mp = rng.normal(0, 0.05, n); mp[:k] += 0.4
        zf, zd, ze = (rng.normal(0, 1, n) for _ in range(3))
        for z in (zf, zd, ze):
            z[:k] += 4
        cal = fit_calibration(llr, mp, zf, zd, ze)
        out = apply_calibration(cal, llr, mp, zf, zd, ze)
        assert np.mean(out["padj"][:k] < 0.05) > 0.9
        assert np.mean(out["padj"][k:] < 0.05) < 0.02
        assert out["p_site"][:k].mean() > 0.9 > out["p_site"][k:].mean() + 0.5

    def test_fallback_and_roundtrip(self) -> None:
        cal = fit_calibration(np.ones(10), np.zeros(10), np.zeros(10), np.zeros(10), np.zeros(10))
        assert cal.mode == "fallback"
        again = Calibration.from_dict(cal.to_dict())
        assert again == cal
        # fixed two-component model on the combined z: 0.5 near z = 2.5, nothing below 0
        zs = np.array([-1.0, 1.0, 2.5, 4.0])
        out = apply_calibration(cal, np.ones(4), np.full(4, np.nan), zs, np.full(4, np.nan), np.full(4, np.nan))
        np.testing.assert_allclose(out["z_combined"], zs)
        assert out["p_site"][0] == 0.0 and out["p_site"][1] < 0.05
        assert 0.4 < out["p_site"][2] < 0.6 and out["p_site"][3] > 0.95
        # a very large score is a probability of 1, not an underflow
        huge = apply_calibration(cal, np.ones(1), np.full(1, np.nan), np.array([45.0]), np.full(1, np.nan), np.full(1, np.nan))
        assert huge["p_site"][0] == pytest.approx(1.0)

    def test_gate_follows_the_combined_test_not_the_llr(self) -> None:
        rng = np.random.default_rng(9)
        n, k = 3000, 60
        mp = rng.normal(0, 0.05, n)
        zf, zd, ze = (rng.normal(0, 1, n) for _ in range(3))
        llr = rng.chisquare(3, n)
        llr[:k] += 500.0                 # huge mixture LLR, but no support from the combined test
        for z in (zf, zd, ze):
            z[k:2 * k] += 4.0            # supported by the combined test, ordinary LLR
        mp[k:2 * k] += 0.4
        cal = fit_calibration(llr, mp, zf, zd, ze)
        out = apply_calibration(cal, llr, mp, zf, zd, ze)
        assert out["p_site"][:k].mean() < 0.1
        assert out["p_site"][k:2 * k].mean() > 0.9
        # the gate is a monotone function of the p-value
        order = np.argsort(out["pvalue"])
        assert (np.diff(out["p_site"][order]) <= 1e-12).all()

    def test_sparse_mixture_fits_still_calibrate_empirically(self) -> None:
        rng = np.random.default_rng(11)
        n, fitted = 1000, 150           # fewer mixture fits than needed, plenty of all-read scores
        llr = np.full(n, np.nan); llr[:fitted] = rng.chisquare(3, fitted)
        mp = np.full(n, np.nan); mp[:fitted] = rng.normal(0, 0.05, fitted)
        zf, zd, ze = (rng.normal(0, 1.5, n) for _ in range(3))
        cal = fit_calibration(llr, mp, zf, zd, ze)
        assert cal.mode == "empirical" and cal.lfdr_grid
        assert (cal.n_sites, cal.n_fitted, cal.n_reference) == (n, fitted, n)
        assert cal.meanpost_center is None                 # too few fits: the posterior difference is left out
        assert np.isnan(apply_calibration(cal, llr, mp, zf, zd, ze)["z_meanpost"]).all()
        assert cal.combined_null[1] > 1.2                 # the inflated spread is learned from the data
        few = fit_calibration(llr[:100], mp[:100], zf[:100], zd[:100], ze[:100])
        assert few.mode == "fallback" and not few.lfdr_grid
        # enough scores but tied central quantiles: no null can be identified, so no certain calls
        nan = np.full(n, np.nan)
        tied = np.zeros(n); tied[:100] = 1.0
        cal = fit_calibration(nan, nan, nan, nan, tied)
        assert cal.mode == "fallback" and cal.combined_null == (0.0, 1.0)
        out = apply_calibration(cal, nan, nan, nan, nan, tied)
        assert out["p_site"].max() < 0.05 and out["padj"].min() > 0.05
        two = np.zeros(n); two[:300] = -3.0               # a pile-up at 0 is not evidence of modification
        cal = fit_calibration(nan, nan, nan, nan, two)
        assert cal.mode == "fallback"
        assert apply_calibration(cal, nan, nan, nan, nan, two)["p_site"].max() == 0.0
        # a narrow but continuous null keeps its own centre: a run-wide shift is not site evidence
        shifted = rng.normal(3.0, 0.4, n)
        cal = fit_calibration(nan, nan, nan, nan, shifted)
        assert cal.mode == "empirical" and cal.combined_null[0] == pytest.approx(3.0, abs=0.1)
        out = apply_calibration(cal, nan, nan, nan, nan, shifted)
        assert 0.3 < np.median(out["pvalue"]) < 0.7 and np.median(out["p_site"]) < 0.2
        # ... also when the scores are quantised and the run is large (many repeated values)
        coarse = np.round(rng.normal(3.0, 0.4, 10 * n), 2)
        nan10 = np.full(10 * n, np.nan)
        cal = fit_calibration(nan10, nan10, nan10, nan10, coarse)
        assert cal.mode == "empirical" and cal.combined_null[0] == pytest.approx(3.0, abs=0.1)
        out = apply_calibration(cal, nan10, nan10, nan10, nan10, coarse)
        assert 0.3 < np.median(out["pvalue"]) < 0.7 and np.median(out["p_site"]) < 0.2

    def test_one_extreme_site_does_not_erase_the_others(self) -> None:
        rng = np.random.default_rng(10)
        n, k = 1000, 20
        mp = rng.normal(0, 1e-5, n)      # posterior differences cluster tightly: a tiny MAD
        zf, zd, ze = (rng.normal(0, 1, n) for _ in range(3))
        for z in (zf, zd, ze):
            z[:k] += 6.0
        llr = rng.chisquare(3, n)
        base = apply_calibration(fit_calibration(llr, mp, zf, zd, ze), llr, mp, zf, zd, ze)
        mp[-1] = 0.9                     # one site with an enormous standardised difference
        out = apply_calibration(fit_calibration(llr, mp, zf, zd, ze), llr, mp, zf, zd, ze)
        assert np.median(base["p_site"][:k]) > 0.99
        assert np.median(out["p_site"][:k]) > 0.99
        assert out["p_site"][-1] == pytest.approx(1.0)

    def test_shallow_sites_do_not_open_the_gate(self) -> None:
        # A large run: most sites have a mixture fit; some are too shallow for anything but the error
        # test, and many of those score exactly 0 (no base-calling error in either sample).
        rng = np.random.default_rng(12)
        n, shallow, k = 200_000, 20_000, 300
        mp = rng.normal(0, 0.05, n)
        zf, zd, ze = (rng.normal(0, 1, n) for _ in range(3))
        llr = rng.chisquare(3, n)
        for z in (zf, zd, ze):
            z[:k] += 4.0
        mp[:k] += 0.4
        for a in (mp, zf, zd, llr):
            a[-shallow:] = np.nan
        ze[-shallow:] = np.where(rng.random(shallow) < 0.7, 0.0, np.round(rng.normal(0, 1, shallow), 1))
        cal = fit_calibration(llr, mp, zf, zd, ze)
        out = apply_calibration(cal, llr, mp, zf, zd, ze)
        assert (cal.n_sites, cal.n_fitted, cal.n_reference) == (n, n - shallow, n - shallow)
        ordinary = slice(k, n - shallow)
        assert np.mean(out["p_site"][ordinary] > 0.5) < 0.001
        assert out["p_site"][ordinary].mean() < 0.01
        assert np.mean(out["p_site"][-shallow:] > 0.5) < 0.001
        assert np.median(out["p_site"][:k]) > 0.9
        # null, p-values and gate of the other sites do not depend on how many shallow sites the run has
        keep = slice(0, n - shallow)
        alone = fit_calibration(llr[keep], mp[keep], zf[keep], zd[keep], ze[keep])
        assert cal.combined_null == pytest.approx(alone.combined_null)
        np.testing.assert_allclose(cal.lfdr_values, alone.lfdr_values)
        ref = apply_calibration(alone, llr[keep], mp[keep], zf[keep], zd[keep], ze[keep])
        np.testing.assert_allclose(out["pvalue"][keep], ref["pvalue"])
        np.testing.assert_allclose(out["p_site"][keep], ref["p_site"])

    def test_a_pile_up_above_the_centre_is_not_carried_to_higher_scores(self) -> None:
        # no mixture fits at all, so every scored site shapes the curve, including a pile-up
        rng = np.random.default_rng(13)
        n = 100_000
        nan = np.full(n, np.nan)
        z = rng.normal(0, 1, n)
        z[: n // 20] = 0.3
        cal = fit_calibration(nan, nan, nan, nan, z)
        assert cal.mode == "empirical"
        out = apply_calibration(cal, nan, nan, nan, nan, z)
        assert np.mean(out["p_site"] > 0.5) < 0.005
        assert out["p_site"][(z > 0.5) & (z < 2.0)].max() < 0.3

    def test_non_increasing_fit(self) -> None:
        fit = _non_increasing(np.array([1.0, 0.4, 1.0, 1.0, 0.2, 0.3, 0.0]), np.ones(7))
        np.testing.assert_allclose(fit, [1.0, 0.8, 0.8, 0.8, 0.25, 0.25, 0.0])
        assert (np.diff(fit) <= 0).all()
        # weights: a heavy point moves its block more; points without weight follow their neighbours
        np.testing.assert_allclose(_non_increasing(np.array([0.2, 1.0]), np.array([3.0, 1.0])), [0.4, 0.4])
        np.testing.assert_allclose(_non_increasing(np.array([0.3, 1.0, 1.0]), np.array([1.0, 0.0, 0.0])), [0.3, 0.3, 0.3])
        np.testing.assert_allclose(_non_increasing(np.array([0.3, 1.0]), np.zeros(2)), [1.0, 1.0])

    @staticmethod
    def _depth_null(rng: np.random.Generator, n: int):
        """Unmodified sites over a wide depth range: the posterior difference has a positive offset that
        decays with depth and a spread ~ 1/sqrt(depth), as in real runs."""
        nn = np.exp(rng.uniform(np.log(5), np.log(300), n)).round()
        ni = np.exp(rng.uniform(np.log(5), np.log(300), n)).round()
        neff = 1 / (1 / nn + 1 / ni)
        mp = 0.6 / np.sqrt(neff) + rng.normal(0, 1, n) * 0.5 / np.sqrt(neff)
        zf, zd, ze = (rng.normal(0, 1, n) for _ in range(3))
        return rng.chisquare(3, n), mp, zf, zd, ze, nn, ni, neff

    def test_posterior_difference_is_calibrated_at_every_depth(self) -> None:
        rng = np.random.default_rng(14)
        llr, mp, zf, zd, ze, nn, ni, neff = self._depth_null(rng, 20_000)
        cal = fit_calibration(llr, mp, zf, zd, ze, n_native=nn, n_ivt=ni)
        out = apply_calibration(cal, llr, mp, zf, zd, ze, n_native=nn, n_ivt=ni)
        assert len(cal.meanpost_offset) > 10 and np.all(np.diff(cal.meanpost_offset_log_depth) > 0)
        for lo, hi in ((0, 6), (6, 15), (15, 40), (40, 1e9)):
            band = (neff >= lo) & (neff < hi)
            z = out["z_meanpost"][band]
            assert abs(np.median(z)) < 0.15 and 0.85 < 1.4826 * np.median(np.abs(z - np.median(z))) < 1.15
            assert np.mean(out["pvalue"][band] < 0.01) < 0.02
        assert (out["padj"] < 0.05).sum() == 0
        # without the read counts (one scale for all depths) the shallow sites dominate the tail
        flat = apply_calibration(fit_calibration(llr, mp, zf, zd, ze), llr, mp, zf, zd, ze)
        shallow = neff < 6
        assert np.mean(flat["pvalue"][shallow] < 0.01) > 3 * np.mean(out["pvalue"][shallow] < 0.01)
        # the calibration round-trips through JSON
        again = Calibration.from_dict(json.loads(json.dumps(cal.to_dict())))
        assert again == cal
        np.testing.assert_allclose(again.meanpost_z(mp, nn, ni), out["z_meanpost"])

    def test_modified_sites_are_found_at_every_depth(self) -> None:
        rng = np.random.default_rng(15)
        llr, mp, zf, zd, ze, nn, ni, neff = self._depth_null(rng, 20_000)
        shallow = np.flatnonzero(neff < 8)[:100]
        deep = np.flatnonzero(neff > 60)[:100]
        for idx in (shallow, deep):
            mp[idx] += 0.5          # half of the native reads modified
            for z in (zf, zd):
                z[idx] += 3.0
        out = apply_calibration(fit_calibration(llr, mp, zf, zd, ze, n_native=nn, n_ivt=ni),
                                llr, mp, zf, zd, ze, n_native=nn, n_ivt=ni)
        # the same shift is stronger evidence with more reads
        assert np.median(out["z_meanpost"][deep]) > np.median(out["z_meanpost"][shallow]) > 1.0
        assert np.mean(out["padj"][deep] < 0.05) > 0.9
        assert np.mean(out["padj"][shallow] < 0.05) > 0.6
        others = np.setdiff1d(np.arange(len(mp)), np.concatenate([shallow, deep]))
        assert np.mean(out["padj"][others] < 0.05) < 0.001
        # one scale for all depths gives the deep sites too little weight
        flat = apply_calibration(fit_calibration(llr, mp, zf, zd, ze), llr, mp, zf, zd, ze)
        assert np.mean(flat["padj"][deep] < 0.05) < np.mean(out["padj"][deep] < 0.05) - 0.1

    def test_depth_offset_curve_merges_tied_depths(self) -> None:
        rng = np.random.default_rng(16)
        n = 5_000
        nn = np.full(n, 20.0); ni = np.full(n, 20.0)
        nn[:200] = 100.0; ni[:200] = 100.0
        mp = rng.normal(0.1, 0.05, n)
        mp[:200] = rng.normal(0.02, 0.02, 200)       # the deep sites have their own, smaller offset
        cal = fit_calibration(np.ones(n), mp, rng.normal(0, 1, n), rng.normal(0, 1, n), rng.normal(0, 1, n),
                              n_native=nn, n_ivt=ni)
        assert len(cal.meanpost_offset) == 2 and np.all(np.diff(cal.meanpost_offset_log_depth) > 0)
        assert cal.meanpost_offset == pytest.approx([0.1, 0.02], abs=0.01)
        z = cal.meanpost_z(mp, nn, ni)
        assert np.isfinite(z).all()
        assert abs(np.median(z[:200])) < 0.2 and abs(np.median(z[200:])) < 0.1   # each depth centred on its own offset

    def test_missing_components(self) -> None:
        cal = fit_calibration(np.ones(10), np.zeros(10), np.zeros(10), np.zeros(10), np.zeros(10))
        nan = np.array([np.nan])
        z = cal.combined_z(nan, np.array([2.0]), nan, np.array([2.0]))
        assert z[0] == pytest.approx(4 / np.sqrt(2))
        both = cal.combined_z(nan, np.array([2.0]), np.array([2.0]), nan)
        assert both[0] == pytest.approx(4 / np.sqrt(2 + 0.7))
        assert np.isnan(cal.combined_z(nan, nan, nan, nan)[0])

    def test_benjamini_hochberg(self) -> None:
        p = np.array([0.01, 0.04, 0.03, np.nan])
        # sorted: 0.01*4/1=0.04, 0.03*4/2=0.06, 0.04*4/3=0.0533, nan->1; then cumulative min from the top
        np.testing.assert_allclose(benjamini_hochberg(p), [0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 1.0])


class TestIntegratedPipeline:
    """run_pipeline_streaming(read_model='integrated') end to end (fake aligner)."""

    def test_outputs_and_resume(self, tmp_path, monkeypatch, caplog) -> None:
        import json
        import importlib

        from tests.test_krill_backend import W, FakeAligner, TestStreamingPipelineWithKrill

        from baleen.eventalign import _krill_backend as kb
        from baleen.eventalign import _pipeline
        from baleen.eventalign._aggregation import INTEGRATED_TSV_COLUMNS, _TSV_COLUMNS

        pysam = importlib.import_module("pysam")
        monkeypatch.setattr(kb, "check_krill", lambda: "0.1.8")
        monkeypatch.setattr(kb, "_get_aligner", lambda chemistry, num_thread: FakeAligner())
        p = TestStreamingPipelineWithKrill()._make_inputs(tmp_path, n_reads=8)
        out_dir = tmp_path / "out"
        kwargs = dict(output_dir=out_dir, min_depth=1, min_mapq=0, use_cuda=False, threads=1,
                      signal_backend="krill", read_model="integrated", keep_intermediate=True)
        args = (p["native_bam"], None, p["native_blow5"], p["ivt_bam"], None, p["ivt_blow5"], p["ref"])
        # Record every DTW call: the raw-sample pass of the DTW / HMM model must not run,
        # only the block-mean pass (signals 5x shorter than the raw windows).
        real_dtw = _pipeline._dtw.dtw_multi_position_pairwise
        dtw_lengths: list[int] = []

        def spy(position_signals, **kw):
            dtw_lengths.extend(len(x) for sigs in position_signals for x in sigs)
            return real_dtw(position_signals, **kw)

        monkeypatch.setattr(_pipeline._dtw, "dtw_multi_position_pairwise", spy)
        outputs, meta = _pipeline.run_pipeline_streaming(*args, **kwargs)
        lines = (out_dir / "site_results.tsv").read_text().splitlines()
        header = lines[0].split("\t")
        assert header == _TSV_COLUMNS + INTEGRATED_TSV_COLUMNS
        rows = [dict(zip(header, l.split("\t"))) for l in lines[1:]]
        assert len(rows) == outputs["n_total_sites"] > 0
        scored = [r for r in rows if r["llr_sm"] != "nan"]
        assert scored and all(0.0 <= float(r["p_site_sm"]) <= 1.0 for r in scored)
        # every site column comes from the integrated model; the DTW / HMM stages are not run
        assert not {"pvalue_combined", "stoichiometry_sm", "pvalue_dtw_hmm", "padj_dtw_hmm"} & set(header)
        assert all(0.0 <= float(r["padj"]) <= 1.0 for r in rows)
        assert outputs["n_significant"] == sum(float(r["padj"]) < 0.05 for r in rows)
        raw_window = 3 * W  # padding = 1: three positions of W samples each
        assert dtw_lengths and max(dtw_lengths) <= raw_window // 5 + 1
        for r in scored:
            assert float(r["stoichiometry"]) == pytest.approx(float(r["p_site_sm"]) * float(r["pi_sm"]), abs=2e-6)
            assert 0.0 <= float(r["mean_p_mod"]) <= float(r["p_site_sm"]) + 1e-6
            assert 0.0 <= float(r["ci_low"]) <= float(r["ci_high"]) <= 1.0 and 0.0 <= float(r["mod_ratio"]) <= 1.0
        unscored = [r for r in rows if r["llr_sm"] == "nan"]
        assert all(r[c] == "nan" for r in unscored for c in ("mod_ratio", "ci_low", "mean_p_mod", "stoichiometry"))
        # the site table does not depend on whether the read BAM is written
        no_bam = tmp_path / "out_nobam"
        with caplog.at_level("WARNING", logger="baleen.eventalign._pipeline"):
            _pipeline.run_pipeline_streaming(*args, **{**kwargs, "output_dir": no_bam, "write_bam": False,
                                                       "read_model": "auto", "run_hmm": False})
        # "auto" resolved to the integrated model (RNA002 input); HMM options do nothing there
        assert any("no effect with the integrated read model" in r.message for r in caplog.records)
        assert (no_bam / "site_results.tsv").read_text() == (out_dir / "site_results.tsv").read_text()
        assert not (no_bam / "read_results.bam").exists()
        cal = json.loads((out_dir / "calibration.json").read_text())
        assert cal["mode"] == "fallback" and cal["model_version"] == "sm-4"  # tiny run
        with pysam.AlignmentFile(str(out_dir / "read_results.bam")) as bam:
            tagged = [a for a in bam.fetch() if a.has_tag("ML")]
        assert tagged
        # resume: nothing is recomputed, outputs are identical
        before = (out_dir / "site_results.tsv").read_text()
        monkeypatch.setattr(_pipeline, "_process_contig_streaming",
                            lambda **kw: (_ for _ in ()).throw(AssertionError("recomputed")))
        _pipeline.run_pipeline_streaming(*args, resume=True, **kwargs)
        assert (out_dir / "site_results.tsv").read_text() == before
        # raw files of another layout are rejected up front, not at finalisation
        params = out_dir / "per_contig" / ".run_params.json"
        fingerprint = json.loads(params.read_text())
        assert fingerprint["params"]["raw_format_version"] == 2
        fingerprint["params"]["raw_format_version"] = 1
        params.write_text(json.dumps(fingerprint))
        with pytest.raises(RuntimeError, match="raw_format_version"):
            _pipeline.run_pipeline_streaming(*args, resume=True, **kwargs)
        # raw files of model versions sm-2 / sm-3 (fingerprint without a scoring version) are reused:
        # only the run-level calibration differs, and it is redone on every run
        fingerprint["params"]["raw_format_version"] = 2
        assert fingerprint["params"].pop("scoring_version") == 1
        for legacy in ("sm-2", "sm-3"):
            params.write_text(json.dumps({**fingerprint, "params": {**fingerprint["params"], "model_version": legacy}}))
            (out_dir / "calibration.json").unlink()
            _pipeline.run_pipeline_streaming(*args, resume=True, **kwargs)
            assert (out_dir / "site_results.tsv").read_text() == before
            assert json.loads((out_dir / "calibration.json").read_text())["model_version"] == "sm-4"
            assert json.loads(params.read_text())["params"]["scoring_version"] == 1
        # ... but not those of older ones
        params.write_text(json.dumps({**fingerprint, "params": {**fingerprint["params"], "model_version": "sm-1"}}))
        with pytest.raises(RuntimeError, match="scoring_version"):
            _pipeline.run_pipeline_streaming(*args, resume=True, **kwargs)

    def test_unknown_read_model_is_rejected(self, tmp_path) -> None:
        from baleen.eventalign import _pipeline

        a = (tmp_path / "n.bam", None, tmp_path / "n.blow5", tmp_path / "i.bam", None,
             tmp_path / "i.blow5", tmp_path / "r.fa")
        with pytest.raises(ValueError, match="read_model"):
            _pipeline.run_pipeline_streaming(*a, read_model="bogus")

    def test_integrated_on_rna004_is_allowed_with_a_warning(self, tmp_path, monkeypatch, caplog) -> None:
        from tests.test_krill_backend import TestStreamingPipelineWithKrill

        from baleen.eventalign import _krill_backend as kb
        from baleen.eventalign import _pipeline, _read_ids

        class Reached(Exception):
            pass

        def stop(*_a, **_k):
            raise Reached

        monkeypatch.setattr(kb, "check_krill", lambda: "0.1.10")
        monkeypatch.setattr(_read_ids, "compute_condition_intersection", stop)
        p = TestStreamingPipelineWithKrill()._make_inputs(tmp_path, n_reads=4)
        args = (p["native_bam"], None, p["native_blow5"], p["ivt_bam"], None, p["ivt_blow5"], p["ref"])
        with caplog.at_level("WARNING", logger="baleen.eventalign._pipeline"), pytest.raises(Reached):
            _pipeline.run_pipeline_streaming(*args, output_dir=tmp_path / "out", signal_backend="krill",
                                             chemistry="rna004", read_model="integrated", use_cuda=False)
        assert any("experimental" in r.message for r in caplog.records)
        caplog.clear()
        with caplog.at_level("INFO", logger="baleen.eventalign._pipeline"), pytest.raises(Reached):
            _pipeline.run_pipeline_streaming(*args, output_dir=tmp_path / "out2", signal_backend="krill",
                                             chemistry="rna004", read_model="auto", use_cuda=False)
        assert any("Read model: dtw-hmm" in r.getMessage() for r in caplog.records)   # the default is unchanged
        assert not any("experimental" in r.message for r in caplog.records)


def test_raw_outputs_for_contig_without_positions(tmp_path) -> None:
    from baleen.eventalign._integrated import RAW_COLUMNS, completed_raw, count_raw_sites, write_raw_outputs
    from baleen.eventalign._pipeline import ContigResult

    empty = ContigResult(contig="c", native_depth=1.0, ivt_depth=1.0, positions={})
    raw, reads = write_raw_outputs(empty, tmp_path, "c")
    assert raw.read_text().strip().split("\t") == RAW_COLUMNS
    assert count_raw_sites(raw) == 0
    assert completed_raw(tmp_path, "c") == (raw, reads)
    reads.unlink()  # both files are needed to finalise
    assert completed_raw(tmp_path, "c") is None


def test_read_call_summaries(tmp_path) -> None:
    from scipy.stats import beta

    from baleen.eventalign._integrated import read_call_summaries

    # reads 0-3 native, 4-5 control; site 10 scored for all, site 12 for natives only, site 11 for none
    npz = tmp_path / "c.reads.npz"
    np.savez_compressed(
        npz,
        read_names=np.array(list("abcdef"), dtype=object),
        is_native=np.array([True] * 4 + [False] * 2),
        row=np.array([0, 1, 2, 3, 4, 5, 0, 1, 2], dtype=np.int32),
        pos=np.array([10] * 6 + [12, 12, 99], dtype=np.int32),   # 99 is not a site of the table
        post=np.array([1.0, 0.96, 0.5, np.nan, 0.2, 0.0, 0.8, 0.4, 1.0], dtype=np.float32),
    )
    out = read_call_summaries(npz, np.array([12, 10, 11]), np.array([0.5, 1.0, 1.0]), mod_threshold=0.9)
    # site 10 (index 1): calls 1, .96, .5 (NaN dropped); control .2, 0
    assert out["mod_ratio"][1] == pytest.approx(2 / 3)
    assert out["mean_p_mod"][1] == pytest.approx((1.0 + 0.96 + 0.5) / 3, abs=1e-6)
    assert out["effect_size"][1] == pytest.approx((1.0 + 0.96 + 0.5) / 3 - 0.1, abs=1e-6)
    assert out["ci_low"][1] == pytest.approx(beta.ppf(0.025, 3, 2))
    assert out["ci_high"][1] == pytest.approx(beta.ppf(0.975, 3, 2))
    # site 12 (index 0): the gate 0.5 scales the calls (.4, .2); no control read -> no effect size
    assert out["mod_ratio"][0] == 0.0 and out["mean_p_mod"][0] == pytest.approx(0.3, abs=1e-6)
    assert np.isnan(out["effect_size"][0])
    # site 11: no scored read
    assert all(np.isnan(out[k][2]) for k in out)
