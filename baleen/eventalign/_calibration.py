"""Run-level calibration of the integrated site statistics.

Fitted once per run (most sites are unmodified, which is what makes an
empirical null possible).  The null and the gate are estimated on the
*reference sites*: those where the single-molecule mixture was fitted, i.e.
with enough reads for all four tests and for read calls.  Shallower sites
are scored against the same null but do not shape it: they are tested on
fewer reads and components, many of them score exactly 0, and a
transcriptome-wide run has a great many of them.  (When a run has too few
fitted sites, all scored sites are the reference.)

- **combined statistic**: the read-posterior difference is robustly
  standardised across sites (median / MAD) and combined with the all-read
  z-scores by Stouffer's method (correcting for the correlation between the
  two signal tests); the result is calibrated against its own empirical
  null (central matching: ``N(m, s)`` fitted to the central quantiles,
  robust to the right tail of modified sites) before converting to
  p-values, then Benjamini-Hochberg over all sites.
- **site gate**: the local false-discovery rate of the calibrated combined
  statistic gives ``P(site modified) = 1 - lfdr``, so the gate and
  ``pvalue`` / ``padj`` are two readings of the same test.  Read calls are
  ``P(site modified) * P(read modified | site modified)``.  The lfdr curve
  uses a kernel no narrower than ``_MIN_BANDWIDTH`` and is made
  non-increasing by isotonic regression.

  (Up to model version ``sm-1`` the gate was the lfdr of ``sqrt(LLR)`` of
  the mixture model.  Its null has a heavy right tail that central matching
  does not capture: in runs without any modification 6-10% of the sites got
  ``P(site modified) > 0.5``, against 0.5% with the combined statistic.
  In ``sm-2`` the null and the curve were estimated on all scored sites and
  the curve was made monotone with a running minimum.  In a
  transcriptome-wide run 4% of the sites are too shallow for any test and
  score exactly 0; that pile-up, resolved by the narrow kernel of a large
  run, dipped the curve just above the null centre and the running minimum
  carried the dip to every higher score: 43% of the sites got
  ``P(site modified) > 0.5``.  The shallow sites also narrowed the null by
  3%, which made the p-values of the other sites too small.)

When a run has too few scored sites for an empirical null, fixed constants
are used instead (``calibration_mode = "fallback"``).

Public API
----------
- ``Calibration``
- ``fit_calibration(llr, meanpost_diff, z_feat, z_dtw, z_err)``
- ``apply_calibration(cal, ...)``
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit
from scipy.stats import norm

MIN_SITES_FOR_EMPIRICAL_NULL = 200
COMPONENT_CORRELATION = 0.35
# Fallback constants, used only for runs with too few sites: the combined z
# is taken at face value (no recalibration), and the gate is the posterior
# of a two-component normal model with a fixed, conservative prior: 95% of
# the sites unmodified, modified sites centred at z = 3 (P(site) = 0.5 at
# z ~ 2.5).
_FALLBACK_COMBINED = (0.0, 1.0)
_FALLBACK_MEANPOST = (0.0, 0.1)
_FALLBACK_PI0 = 0.95
_FALLBACK_ALT_MEAN = 3.0
# The empirical null is a normal fitted to these central quantiles.  When
# fewer than _MIN_DISTINCT_QUANTILES of them differ (the scores take only a
# few values, e.g. a discrete error test alone), they do not resolve a
# spread and the fit is not attempted.  Counting distinct quantiles, not
# distinct scores, keeps the decision independent of the number of sites.
_NULL_QUANTILES = np.linspace(0.05, 0.75, 15)
_MIN_DISTINCT_QUANTILES = 8
_LFDR_GRID = 2000
# The lfdr curve is tabulated on a fixed range of null-standardised scores,
# so that a few extreme sites cannot stretch the grid and blur it where the
# other sites are.  Below the range the lfdr is 1, above it 0.
_LFDR_RANGE = (-8.0, 12.0)
# Kernel bandwidth floor, in null standard deviations.  The rule-of-thumb
# bandwidth shrinks with the number of sites; below this the curve would
# resolve structure finer than the test itself (repeated or quantised
# scores), which says nothing about modification.
_MIN_BANDWIDTH = 0.1
# The kernel estimate is computed from counts on a lattice this many times
# finer than the bandwidth (its cost then does not grow with the run).
_BINS_PER_BANDWIDTH = 50


def null_fit(values: NDArray[np.float64]) -> tuple[float, float]:
    """Fit ``N(m, s)`` to the 5-75% quantiles of ``values`` (central matching)."""
    v = values[np.isfinite(values)]
    qs = _NULL_QUANTILES
    emp = np.quantile(v, qs)
    zq = norm.ppf(qs)
    m, s = np.linalg.lstsq(np.vstack([np.ones_like(zq), zq]).T, emp, rcond=None)[0]
    if not np.isfinite(s) or s <= 0:
        lo = v[v <= np.quantile(v, 0.8)]
        m = float(np.median(lo))
        s = float(1.4826 * np.median(np.abs(lo - m))) + 1e-9
    return float(m), float(s)


def _non_increasing(values: NDArray[np.float64], weights: NDArray[np.float64]) -> NDArray[np.float64]:
    """Weighted least-squares non-increasing fit to ``values`` (pool adjacent violators).

    A stretch that rises is replaced by its weighted mean, so a local dip
    is shared with the values after it instead of being carried over to all
    of them, as a running minimum would do.
    """
    means: list[float] = []
    wsum: list[float] = []
    size: list[int] = []
    for v, w in zip(values.tolist(), weights.tolist()):
        means.append(v)
        wsum.append(w)
        size.append(1)
        while len(means) > 1 and means[-2] < means[-1]:
            v1, w1, n1 = means.pop(), wsum.pop(), size.pop()
            total = wsum[-1] + w1
            means[-1] = (means[-1] * wsum[-1] + v1 * w1) / total if total > 0 else max(means[-1], v1)
            wsum[-1] = total
            size[-1] += n1
    return np.repeat(means, size)


def _lfdr_curve(z: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Grid and monotone local fdr for null-standardised scores ``z``."""
    iqr = (np.quantile(z, 0.75) - np.quantile(z, 0.25)) / 1.34
    spread = min(z.std(), iqr) if iqr > 0 else z.std()
    bw = max(0.9 * max(spread, 1e-3) * len(z) ** -0.2, _MIN_BANDWIDTH)
    grid = np.linspace(*_LFDR_RANGE, _LFDR_GRID)
    step = bw / _BINS_PER_BANDWIDTH
    low = _LFDR_RANGE[0] - 6.0 * bw  # scores further out do not reach the grid
    n_bins = int(np.ceil((_LFDR_RANGE[1] + 6.0 * bw - low) / step))
    index = np.floor((z - low) / step)
    counts = np.bincount(index[(index >= 0) & (index < n_bins)].astype(np.int64), minlength=n_bins)
    filled = np.flatnonzero(counts)
    dens = np.zeros(len(grid))
    for chunk in np.array_split(filled, max(1, len(filled) // 2000)):
        centres = low + (chunk + 0.5) * step
        dens += np.exp(-0.5 * ((grid[:, None] - centres[None, :]) / bw) ** 2) @ counts[chunk]
    dens /= len(z) * bw * np.sqrt(2 * np.pi)
    pi0 = float(np.clip(np.mean(np.abs(z) < 1) / (norm.cdf(1) - norm.cdf(-1)), 0.5, 1.0))
    lfdr = np.clip(pi0 * norm.pdf(grid) / np.maximum(dens, 1e-300), 0.0, 1.0)
    right = grid >= 0
    # non-increasing above the null centre; each grid point weighs as many sites as it stands for
    lfdr[right] = _non_increasing(lfdr[right], dens[right])
    lfdr[~right] = 1.0
    return grid, lfdr


def benjamini_hochberg(p: NDArray[np.float64]) -> NDArray[np.float64]:
    """BH-adjusted p-values (NaN p-values count as 1)."""
    p = np.where(np.isfinite(p), p, 1.0)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(adj, 1.0)
    return out


@dataclass
class Calibration:
    """Run-level calibration constants (serialisable to JSON)."""

    mode: str
    n_sites: int
    """Sites with a finite combined statistic (those that get a p-value)."""
    n_fitted: int
    """Sites where the single-molecule mixture could be fitted."""
    combined_null: tuple[float, float]
    meanpost_center: tuple[float, float]
    lfdr_grid: list[float] = field(default_factory=list)
    lfdr_values: list[float] = field(default_factory=list)
    correlation: float = COMPONENT_CORRELATION
    n_reference: int = 0
    """Sites the empirical null and the lfdr curve were estimated on (0 in fallback mode)."""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Calibration":
        d = dict(d)
        for k in ("combined_null", "meanpost_center"):
            d[k] = tuple(d[k])
        return cls(**d)

    def site_probability(self, combined: NDArray[np.float64]) -> NDArray[np.float64]:
        """P(site modified) from the combined z (0 where it is missing)."""
        m, s = self.combined_null
        z = (np.asarray(combined, dtype=np.float64) - m) / s
        out = np.zeros(len(z))
        ok = np.isfinite(z)
        if self.lfdr_grid:
            out[ok] = 1.0 - np.interp(z[ok], self.lfdr_grid, self.lfdr_values, left=1.0, right=0.0)
        else:  # fallback: fixed two-component normal model, from the log odds (no underflow)
            log_odds = (_FALLBACK_ALT_MEAN * z[ok] - 0.5 * _FALLBACK_ALT_MEAN ** 2
                        - np.log(_FALLBACK_PI0 / (1.0 - _FALLBACK_PI0)))
            out[ok] = np.where(z[ok] > 0, expit(log_odds), 0.0)
        return out

    def combined_z(
        self,
        meanpost_diff: NDArray[np.float64],
        z_feat: NDArray[np.float64],
        z_dtw: NDArray[np.float64],
        z_err: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Stouffer combination of the four components.

        The two signal tests (``z_feat``, ``z_dtw``) are correlated (rho ~
        ``correlation``), which the denominator accounts for:
        ``sqrt(k + 2 * rho)`` when both are present, ``sqrt(k)`` otherwise.
        Missing components contribute 0; a site with none at all gets NaN.
        """
        c, s = self.meanpost_center
        z_mp = (np.asarray(meanpost_diff, dtype=np.float64) - c) / s
        comps = np.vstack([z_mp, z_feat, z_dtw, z_err]).astype(np.float64)
        present = np.isfinite(comps)
        k = present.sum(0)
        total = np.where(present, comps, 0.0).sum(0)
        both_signal = present[1] & present[2]
        denom = np.sqrt(k + 2.0 * self.correlation * both_signal)
        with np.errstate(invalid="ignore", divide="ignore"):
            z = total / denom
        z[k == 0] = np.nan
        return z

    def pvalues(self, combined: NDArray[np.float64]) -> NDArray[np.float64]:
        """Upper-tail p-values of the combined z against the fitted null (1 if NaN)."""
        m, s = self.combined_null
        p = norm.sf((np.asarray(combined, dtype=np.float64) - m) / s)
        return np.where(np.isfinite(p), p, 1.0)


def fit_calibration(
    llr: NDArray[np.float64],
    meanpost_diff: NDArray[np.float64],
    z_feat: NDArray[np.float64],
    z_dtw: NDArray[np.float64],
    z_err: NDArray[np.float64],
    *,
    min_sites: int = MIN_SITES_FOR_EMPIRICAL_NULL,
) -> Calibration:
    """Fit the run-level calibration from all sites' raw statistics."""
    llr = np.asarray(llr, dtype=np.float64)
    mp = np.asarray(meanpost_diff, dtype=np.float64)
    mp_ok = mp[np.isfinite(mp)]
    n_fitted = int(np.isfinite(llr).sum())
    # The posterior difference needs enough mixture fits to be standardised
    # empirically; the all-read components exist without a fit, so the null of
    # the combined statistic is decided separately, on its own count.
    if len(mp_ok) >= min_sites:
        med = float(np.median(mp_ok))
        mad = float(1.4826 * np.median(np.abs(mp_ok - med))) or float(mp_ok.std()) or 1.0
        center = (med, mad)
    else:
        center = _FALLBACK_MEANPOST
    cal = Calibration(mode="fallback", n_sites=0, n_fitted=n_fitted,
                      combined_null=_FALLBACK_COMBINED, meanpost_center=center)
    comb = cal.combined_z(mp, z_feat, z_dtw, z_err)
    scored = np.isfinite(comb)
    cal.n_sites = int(scored.sum())
    reference = comb[scored & np.isfinite(mp)]
    if len(reference) < min_sites:
        reference = comb[scored]
    if len(reference) < min_sites:
        return cal
    if len(np.unique(np.quantile(reference, _NULL_QUANTILES))) < _MIN_DISTINCT_QUANTILES:
        return cal  # tied scores: the central quantiles do not resolve a null
    null = null_fit(reference)
    if not (np.isfinite(null[0]) and np.isfinite(null[1]) and null[1] > 0):
        return cal
    cal.mode = "empirical"
    cal.combined_null = null
    cal.n_reference = len(reference)
    grid, lfdr = _lfdr_curve((reference - null[0]) / null[1])
    cal.lfdr_grid, cal.lfdr_values = grid.tolist(), lfdr.tolist()
    return cal


def apply_calibration(
    cal: Calibration,
    llr: NDArray[np.float64],
    meanpost_diff: NDArray[np.float64],
    z_feat: NDArray[np.float64],
    z_dtw: NDArray[np.float64],
    z_err: NDArray[np.float64],
    *,
    padj_scope: Optional[NDArray[np.bool_]] = None,
) -> dict[str, NDArray[np.float64]]:
    """Per-site calibrated outputs: ``p_site``, ``z_combined``, ``pvalue``, ``padj``.

    ``padj`` is BH over all given sites (``padj_scope`` may restrict which
    sites enter the correction; the others get ``padj = 1``).
    """
    comb = cal.combined_z(meanpost_diff, z_feat, z_dtw, z_err)
    p = cal.pvalues(comb)
    padj = np.ones(len(p))
    scope = np.ones(len(p), dtype=bool) if padj_scope is None else padj_scope
    padj[scope] = benjamini_hochberg(p[scope])
    return {"p_site": cal.site_probability(comb), "z_combined": comb, "pvalue": p, "padj": padj}
