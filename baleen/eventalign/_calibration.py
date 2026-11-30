"""Run-level calibration of the integrated site statistics.

Fitted once over all sites of a run (most sites are unmodified, which is
what makes an empirical null possible):

- **site gate**: ``t = sqrt(LLR)``; a null ``N(m, s)`` is fitted to the
  central quantiles of ``t`` (central matching, robust to the heavy right
  tail of modified sites); the local false-discovery rate of each site gives
  ``P(site modified) = 1 - lfdr``.  Read calls are
  ``P(site modified) * P(read modified | site modified)``.
- **combined statistic**: the read-posterior difference is robustly
  standardised across sites (median / MAD) and combined with the all-read
  z-scores by Stouffer's method (correcting for the correlation between the
  two signal tests); the result
  is calibrated against its own empirical null (central matching) before
  converting to p-values, then Benjamini-Hochberg over all sites.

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
from scipy.stats import norm

MIN_SITES_FOR_EMPIRICAL_NULL = 200
COMPONENT_CORRELATION = 0.35
# Fallback constants (null of sqrt(LLR) and of the combined z), used only
# for runs with too few sites.  They correspond to "no recalibration": the
# combined z is taken at face value and the gate uses a conservative
# null centred at sqrt(LLR) = 2 with unit spread.
_FALLBACK_GATE = (2.0, 1.0)
_FALLBACK_COMBINED = (0.0, 1.0)
_FALLBACK_MEANPOST = (0.0, 0.1)
_LFDR_GRID = 2000


def null_fit(values: NDArray[np.float64]) -> tuple[float, float]:
    """Fit ``N(m, s)`` to the 5-75% quantiles of ``values`` (central matching)."""
    v = values[np.isfinite(values)]
    qs = np.linspace(0.05, 0.75, 15)
    emp = np.quantile(v, qs)
    zq = norm.ppf(qs)
    m, s = np.linalg.lstsq(np.vstack([np.ones_like(zq), zq]).T, emp, rcond=None)[0]
    if not np.isfinite(s) or s <= 0:
        lo = v[v <= np.quantile(v, 0.8)]
        m = float(np.median(lo))
        s = float(1.4826 * np.median(np.abs(lo - m))) + 1e-9
    return float(m), float(s)


def _lfdr_curve(z: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Grid and monotone local fdr for null-standardised scores ``z``."""
    iqr = (np.quantile(z, 0.75) - np.quantile(z, 0.25)) / 1.34
    spread = min(z.std(), iqr) if iqr > 0 else z.std()
    bw = 0.9 * max(spread, 1e-3) * len(z) ** -0.2
    grid = np.linspace(z.min() - 1, z.max() + 1, _LFDR_GRID)
    dens = np.zeros(len(grid))
    for chunk in np.array_split(z, max(1, len(z) // 5000)):
        dens += np.exp(-0.5 * ((grid[:, None] - chunk[None, :]) / bw) ** 2).sum(1)
    dens /= len(z) * bw * np.sqrt(2 * np.pi)
    pi0 = float(np.clip(np.mean(np.abs(z) < 1) / (norm.cdf(1) - norm.cdf(-1)), 0.5, 1.0))
    lfdr = np.clip(pi0 * norm.pdf(grid) / np.maximum(dens, 1e-300), 0.0, 1.0)
    right = grid >= 0
    lfdr[right] = np.minimum.accumulate(lfdr[right])  # non-increasing above the null centre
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
    gate_null: tuple[float, float]
    combined_null: tuple[float, float]
    meanpost_center: tuple[float, float]
    lfdr_grid: list[float] = field(default_factory=list)
    lfdr_values: list[float] = field(default_factory=list)
    correlation: float = COMPONENT_CORRELATION

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Calibration":
        d = dict(d)
        for k in ("gate_null", "combined_null", "meanpost_center"):
            d[k] = tuple(d[k])
        return cls(**d)

    def site_probability(self, llr: NDArray[np.float64]) -> NDArray[np.float64]:
        """P(site modified) from the mixture LLR (0 where the LLR is missing)."""
        t = np.sqrt(np.maximum(np.asarray(llr, dtype=np.float64), 0.0))
        m, s = self.gate_null
        z = (t - m) / s
        out = np.zeros(len(t))
        ok = np.isfinite(z)
        if self.lfdr_grid:
            out[ok] = 1.0 - np.interp(z[ok], self.lfdr_grid, self.lfdr_values, left=1.0, right=0.0)
        else:  # fallback: one-sided normal tail as a stand-in for 1 - lfdr
            out[ok] = norm.cdf(z[ok]) * (z[ok] > 0)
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
    t = np.sqrt(np.maximum(llr, 0.0))
    t_ok = t[np.isfinite(t)]
    mp = np.asarray(meanpost_diff, dtype=np.float64)
    mp_ok = mp[np.isfinite(mp)]
    n_sites = int(np.isfinite(llr).sum())
    if n_sites < min_sites or len(mp_ok) < min_sites:
        cal = Calibration(
            mode="fallback", n_sites=n_sites, gate_null=_FALLBACK_GATE,
            combined_null=_FALLBACK_COMBINED, meanpost_center=_FALLBACK_MEANPOST,
        )
        return cal
    gate = null_fit(t_ok)
    z_gate = (t_ok - gate[0]) / gate[1]
    grid, lfdr = _lfdr_curve(z_gate)
    med = float(np.median(mp_ok))
    mad = float(1.4826 * np.median(np.abs(mp_ok - med))) or float(mp_ok.std()) or 1.0
    cal = Calibration(
        mode="empirical", n_sites=n_sites, gate_null=gate, combined_null=(0.0, 1.0),
        meanpost_center=(med, mad), lfdr_grid=grid.tolist(), lfdr_values=lfdr.tolist(),
    )
    comb = cal.combined_z(mp, z_feat, z_dtw, z_err)
    comb_ok = comb[np.isfinite(comb)]
    if len(comb_ok) >= min_sites:
        cal.combined_null = null_fit(comb_ok)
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
    return {"p_site": cal.site_probability(llr), "z_combined": comb, "pvalue": p, "padj": padj}
