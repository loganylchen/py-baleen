"""Per-site statistics combined with the single-molecule model.

Each statistic compares native with control reads at one position and is
oriented so that larger means "more evidence of modification":

- ``z_feat``: Mann-Whitney z of each read's median distance to the control
  reads, where read-to-read distance is the Euclidean distance between their
  mean-current profiles over p-2..p+2 (each position scaled by the control
  spread; pairwise-complete);
- ``z_dtw``: Mann-Whitney z of the block-mean DTW distance to the control
  reads at p;
- ``z_err``: one-sided G-test (native > control) on the base-calling error
  count at p (mismatch + deletion + insertion vs match), as a z-score;
- ``meanpost_diff``: mean single-molecule posterior of native minus control
  reads (standardised across sites later, during calibration).

Public API
----------
- ``SiteStats``
- ``site_statistics(table, fits, positions)``
- ``mwu_z``, ``g_test_onesided``, ``z_from_p``
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping
import warnings

import numpy as np
from numpy.typing import NDArray
from scipy.stats import chi2, norm, rankdata

from baleen.eventalign._features import CODE_DELETION, CODE_MATCH, CODE_MISMATCH, ReadFeatureTable
from baleen.eventalign._single_molecule import SiteFit

FEATURE_HALF_WINDOW = 2
Z_FLOOR = -3.0
Z_CEIL = 40.0


@dataclass
class SiteStats:
    position: int
    llr_sm: float = np.nan
    pi_sm: float = np.nan
    meanpost_diff: float = np.nan
    z_feat: float = np.nan
    z_dtw: float = np.nan
    z_err: float = np.nan
    n_sm_native: int = 0
    n_sm_ivt: int = 0


def mwu_z(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    """Normal-approximation z of the Mann-Whitney U for ``a > b`` (NaNs dropped)."""
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return np.nan
    r = rankdata(np.concatenate([a, b]))
    u = r[:n1].sum() - n1 * (n1 + 1) / 2
    return float((u - n1 * n2 / 2) / np.sqrt(n1 * n2 * (n1 + n2 + 1) / 12))


def g_test_onesided(e1: float, n1: float, e2: float, n2: float) -> float:
    """One-sided G-test that the error fraction of group 1 exceeds group 2; returns p."""
    tab = np.array([[e1, n1 - e1], [e2, n2 - e2]], dtype=np.float64)
    tot = tab.sum()
    if tot <= 0 or n1 <= 0 or n2 <= 0:
        return 1.0
    exp = tab.sum(1, keepdims=True) * tab.sum(0, keepdims=True) / tot
    with np.errstate(divide="ignore", invalid="ignore"):
        g = 2.0 * np.nansum(np.where(tab > 0, tab * np.log(tab / exp), 0.0))
    p = float(chi2.sf(g, 1))
    return p / 2 if e1 / n1 > e2 / n2 else 1 - p / 2


def z_from_p(p: float, floor: float = Z_FLOOR, ceil: float = Z_CEIL) -> float:
    """Upper-tail z of a p-value, clipped to ``[floor, ceil]``."""
    return float(np.clip(norm.isf(np.clip(p, 1e-300, 1 - 1e-12)), floor, ceil))


def _median_distance_to_control(dist: NDArray[np.float64], is_native: NDArray[np.bool_]) -> NDArray[np.float64]:
    nat, ctl = np.where(is_native)[0], np.where(~is_native)[0]
    out = np.full(len(dist), np.nan)
    if len(ctl) == 0:
        return out
    out[nat] = np.median(dist[np.ix_(nat, ctl)], axis=1)
    if len(ctl) > 1:
        cc = dist[np.ix_(ctl, ctl)].copy()
        np.fill_diagonal(cc, np.nan)
        out[ctl] = np.nanmedian(cc, axis=1)
    return out


def _feature_distance(x: NDArray[np.float64], is_native: NDArray[np.bool_]) -> NDArray[np.float64]:
    """Pairwise-complete Euclidean distance; columns scaled by the control SD."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # columns with < 2 control values
        sd = np.nanstd(x[~is_native], axis=0)
    sd[~np.isfinite(sd) | (sd < 1e-6)] = 1.0
    x = x / sd
    ok = np.isfinite(x)
    x0 = np.where(ok, x, 0.0)
    okf = ok.astype(np.float64)
    sq = (x0 ** 2) @ okf.T + okf @ (x0 ** 2).T - 2.0 * x0 @ x0.T
    cnt = okf @ okf.T
    d = np.sqrt(np.maximum(sq, 0.0) / np.maximum(cnt, 1.0)) * np.sqrt(x.shape[1])
    if (cnt == 0).any():
        d[cnt == 0] = np.nanmax(d) if np.isfinite(d).any() else 0.0
    return d


def site_statistics(
    table: ReadFeatureTable,
    fits: Mapping[int, SiteFit],
    positions: Iterable[int],
) -> dict[int, SiteStats]:
    """Compute :class:`SiteStats` for every position."""
    out: dict[int, SiteStats] = {}
    is_nat = table.is_native
    for p in positions:
        p = int(p)
        st = SiteStats(position=p)
        col = table.column(p)
        fit = fits.get(p)
        if fit is not None:
            nat_rows = table.is_native[fit.rows]
            st.llr_sm, st.pi_sm = fit.llr, fit.pi
            st.n_sm_native, st.n_sm_ivt = fit.n_native, fit.n_control
            st.meanpost_diff = float(np.mean(fit.post[nat_rows]) - np.mean(fit.post[~nat_rows]))
        if 0 <= col < table.n_columns:
            # all-read error test
            code = table.code[:, col]
            ins = table.ins[:, col]
            covered = code >= 0
            err = ((code == CODE_MISMATCH) | (code == CODE_DELETION)).astype(int) \
                + ((ins == 1) & covered & (code != CODE_DELETION)).astype(int)
            match = (code == CODE_MATCH).astype(int)
            e1, e2 = err[is_nat & covered].sum(), err[~is_nat & covered].sum()
            n1, n2 = e1 + match[is_nat].sum(), e2 + match[~is_nat].sum()
            st.z_err = z_from_p(g_test_onesided(e1, n1, e2, n2))
            # block-mean DTW distance to control
            if table.d2c_bm5 is not None:
                d = table.d2c_bm5[:, col].astype(np.float64)
                st.z_dtw = mwu_z(d[is_nat], d[~is_nat])
            # mean-current profile distance to control, for reads with signal at p
            has = np.isfinite(table.ev_mean[:, col])
            if has[is_nat].sum() >= 2 and has[~is_nat].sum() >= 2:
                lo, hi = col - FEATURE_HALF_WINDOW, col + FEATURE_HALF_WINDOW + 1
                win = np.full((int(has.sum()), hi - lo), np.nan)
                ok = (np.arange(lo, hi) >= 0) & (np.arange(lo, hi) < table.n_columns)
                win[:, ok] = table.ev_mean[has][:, np.arange(lo, hi)[ok]]
                sub_nat = is_nat[has]
                d2c = _median_distance_to_control(_feature_distance(win, sub_nat), sub_nat)
                st.z_feat = mwu_z(d2c[sub_nat], d2c[~sub_nat])
        out[p] = st
    return out
