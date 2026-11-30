"""Single-molecule two-component model per site (signal + base-calling evidence).

For a site at reference position ``p`` every read contributes three blocks
of evidence (from :class:`~baleen.eventalign._features.ReadFeatureTable`):

- **signal**: read-normalised mean current at the k-mer centres p-2..p+2 and
  the log block-mean DTW distance to the control reads at the same
  positions;
- **base calling**: alignment state (match / mismatch / deletion) and the
  insertion-after flag at bases p-1..p+1;
- **quality**: read-normalised base quality at p-1..p+1.

Unmodified reads follow ``f0``, fitted on the control reads (multivariate
Student-t, nu = 4, shrunk covariance, missing values marginalised, for the
continuous blocks; Dirichlet-smoothed categorical rates for the alignment
states).  Modified reads follow ``f1``: the continuous blocks are ``f0``
shifted (``delta``) and inflated (``lambda`` in [1, 9]); the categorical rates
are free with a prior centred on ``f0``.  Native reads are a mixture
``(1 - pi) f0 + pi f1`` fitted by EM.  Per read: the posterior
P(modified | site modified); per site: ``pi`` (stoichiometry) and the
log-likelihood ratio against ``pi = 0``.

This is a port of the research prototype that was benchmarked on RNA002
rRNA (read-level truth) and HEK293T m6A; the production fit is a single fit
per site (the benchmark's cross-fitting only served to score held-out reads).

Public API
----------
- ``SiteFit``
- ``normalise_features(table)``
- ``fit_site(norm, table, position)``
- ``score_contig(table, positions)``
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
from numpy.typing import NDArray
from scipy.special import gammaln

from baleen.eventalign._features import CODE_NONE, QUAL_NONE, ReadFeatureTable

NU = 4.0
SIGNAL_HALF_WINDOW = 2
BASECALL_HALF_WINDOW = 1
MIN_NATIVE_READS = 5
MIN_CONTROL_READS = 5
_EM_MAX_ITER = 50
_EM_TOL = 1e-6
_T_FIT_ITER = 20
_SHRINK = 0.2
_CAT_PRIOR = 1.0
_F1_CAT_PRIOR = 10.0


@dataclass
class SiteFit:
    """Model fit at one position."""

    position: int
    pi: float
    llr: float
    rows: NDArray[np.int64]
    """Feature-table rows of the reads used (native and control)."""
    post: NDArray[np.float64]
    """P(read modified | site modified) for each row in ``rows``."""
    n_native: int
    n_control: int


@dataclass
class NormalisedFeatures:
    """Per-read normalised arrays aligned with a ``ReadFeatureTable``."""

    mean: NDArray[np.float64]
    log_d2c: NDArray[np.float64]
    qual: NDArray[np.float64]


def normalise_features(table: ReadFeatureTable) -> NormalisedFeatures:
    """Remove per-read global effects.

    The mean current is corrected by each read's median offset from the
    control reads' per-position medians (over the whole contig); base
    quality is taken relative to the read's median quality (+20).  DTW
    distances are only log-transformed.
    """
    ctrl = ~table.is_native
    mean = table.ev_mean.astype(np.float64)
    if ctrl.any() and mean.size:
        with np.errstate(all="ignore"):
            med = _nanmedian_cols(mean[ctrl])
            off = _nanmedian_rows(mean - med[None, :])
        mean = mean - np.where(np.isfinite(off), off, 0.0)[:, None]
    d2c = table.d2c_bm5 if table.d2c_bm5 is not None else np.full(table.ev_mean.shape, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_d2c = np.log(np.maximum(d2c.astype(np.float64), 1e-3))
    log_d2c[~np.isfinite(d2c)] = np.nan
    q = table.qual.astype(np.float64)
    q[table.qual == QUAL_NONE] = np.nan
    with np.errstate(all="ignore"):
        qm = _nanmedian_rows(q)
    q = q - np.where(np.isfinite(qm), qm, 0.0)[:, None] + 20.0
    q = np.where(np.isfinite(q), np.clip(q, 0.0, 254.0), np.nan)
    return NormalisedFeatures(mean=mean, log_d2c=log_d2c, qual=q)


def _nanmedian_cols(a: NDArray[np.float64]) -> NDArray[np.float64]:
    out = np.full(a.shape[1], np.nan)
    ok = np.isfinite(a).any(axis=0)
    if ok.any():
        out[ok] = np.nanmedian(a[:, ok], axis=0)
    return out


def _nanmedian_rows(a: NDArray[np.float64]) -> NDArray[np.float64]:
    out = np.full(a.shape[0], np.nan)
    ok = np.isfinite(a).any(axis=1)
    if ok.any():
        out[ok] = np.nanmedian(a[ok], axis=1)
    return out


# ----------------------------------------------------------------------------- windows
def _window(arr: NDArray, table: ReadFeatureTable, position: int, half: int, fill: float) -> NDArray:
    cols = np.arange(position - half, position + half + 1) - 1 - table.pos_offset
    out = np.full((arr.shape[0], len(cols)), fill, dtype=np.float64 if np.isnan(fill) else arr.dtype)
    ok = (cols >= 0) & (cols < table.n_columns)
    out[:, ok] = arr[:, cols[ok]]
    return out


# ----------------------------------------------------------------------------- multivariate t, missing data
class _Patterns:
    """Rows of a data block grouped by their missing-value pattern (computed once)."""

    def __init__(self, x: NDArray[np.float64]) -> None:
        self.mask = np.isfinite(x)
        self.groups: list[tuple[NDArray[np.int64], NDArray[np.bool_]]] = []
        if x.shape[1] == 0 or x.shape[0] == 0:
            return
        keys = np.packbits(self.mask, axis=1)
        _, inv = np.unique(keys, axis=0, return_inverse=True)
        inv = np.asarray(inv).ravel()
        for g in np.unique(inv):
            rows = np.where(inv == g)[0]
            self.groups.append((rows, self.mask[rows[0]]))


def _t_logpdf(
    x: NDArray[np.float64], pat: _Patterns, mu: NDArray[np.float64], s: NDArray[np.float64], nu: float = NU,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64]]:
    """Log density of rows of ``x`` under t(mu, s, nu), marginalising missing
    entries; also the squared Mahalanobis distances and observed counts."""
    n = x.shape[0]
    out = np.zeros(n)
    maha = np.zeros(n)
    nobs = np.zeros(n, dtype=np.int64)
    for rows, obs in pat.groups:
        k = int(obs.sum())
        nobs[rows] = k
        if k == 0:
            continue
        so = s[np.ix_(obs, obs)]
        try:
            lc = np.linalg.cholesky(so)
        except np.linalg.LinAlgError:
            lc = np.linalg.cholesky(so + 1e-6 * np.eye(k))
        d = x[np.ix_(rows, np.where(obs)[0])] - mu[obs]
        sol = np.linalg.solve(lc, d.T)
        m2 = (sol ** 2).sum(0)
        logdet = 2.0 * np.log(np.diag(lc)).sum()
        out[rows] = (gammaln((nu + k) / 2) - gammaln(nu / 2) - 0.5 * k * np.log(nu * np.pi) - 0.5 * logdet
                     - 0.5 * (nu + k) * np.log1p(m2 / nu))
        maha[rows] = m2
    return out, maha, nobs


def _impute(x: NDArray[np.float64], mu: NDArray[np.float64]) -> NDArray[np.float64]:
    y = x.copy()
    m = ~np.isfinite(y)
    y[m] = np.broadcast_to(mu, y.shape)[m]
    return y


def _fit_t(x: NDArray[np.float64], pat: _Patterns) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Robust location / scatter (multivariate-t EM; missing values imputed by the current mean)."""
    n, d = x.shape
    with np.errstate(all="ignore"):
        mu = np.nanmedian(x, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    y = _impute(x, mu)
    s = np.atleast_2d(np.cov(y.T)) if n > 2 else np.eye(d)
    for _ in range(_T_FIT_ITER):
        s = (1 - _SHRINK) * s + _SHRINK * np.diag(np.diag(s)) + 1e-6 * np.eye(d)
        _, m2, k = _t_logpdf(x, pat, mu, s)
        u = (NU + k) / (NU + m2)
        mu = (u[:, None] * y).sum(0) / u.sum()
        y = _impute(x, mu)
        dev = y - mu
        s = (u[:, None, None] * dev[:, :, None] * dev[:, None, :]).sum(0) / n
    s = (1 - _SHRINK) * s + _SHRINK * np.diag(np.diag(s)) + 1e-6 * np.eye(d)
    return mu, s


# ----------------------------------------------------------------------------- blocks
class _ContinuousBlock:
    """t-distributed block: f0 = t(mu0, S0); f1 = t(mu0 + delta, lambda * S0)."""

    def __init__(self, x_ctrl: NDArray[np.float64], x_nat: NDArray[np.float64]) -> None:
        self.keep = np.isfinite(x_ctrl).any(axis=0)
        self.xc = x_ctrl[:, self.keep]
        self.xn = x_nat[:, self.keep]
        self.pc = _Patterns(self.xc)
        self.pn = _Patterns(self.xn)
        if self.keep.any():
            self.mu0, self.s0 = _fit_t(self.xc, self.pc)
        else:
            self.mu0, self.s0 = np.zeros(0), np.zeros((0, 0))
        self.delta = np.zeros(self.mu0.shape)
        self.lam = 1.0

    def logp0(self, ctrl: bool) -> NDArray[np.float64]:
        x, pat = (self.xc, self.pc) if ctrl else (self.xn, self.pn)
        return _t_logpdf(x, pat, self.mu0, self.s0)[0]

    def logp1(self, ctrl: bool) -> NDArray[np.float64]:
        x, pat = (self.xc, self.pc) if ctrl else (self.xn, self.pn)
        return _t_logpdf(x, pat, self.mu0 + self.delta, self.lam * self.s0)[0]

    def mstep(self, r: NDArray[np.float64]) -> None:
        if not self.keep.any():
            return
        mu1, s1 = self.mu0 + self.delta, self.lam * self.s0
        _, m2, k = _t_logpdf(self.xn, self.pn, mu1, s1)
        u = r * (NU + k) / (NU + m2)
        if u.sum() < 1e-6:
            return
        y = _impute(self.xn, mu1)
        self.delta = (u[:, None] * (y - self.mu0)).sum(0) / (u.sum() + 1.0)  # weak shrinkage to 0
        _, m2b, k = _t_logpdf(self.xn, self.pn, self.mu0 + self.delta, self.s0)
        self.lam = float(np.clip((u * m2b / np.maximum(k, 1)).sum() / max(r.sum(), 1e-6), 1.0, 9.0))


def _cat_counts(code: NDArray[np.int8], ins: NDArray[np.int8], w: Optional[NDArray[np.float64]] = None):
    w = np.ones(len(code)) if w is None else w
    c = np.stack([((code == s) * w[:, None]).sum(0) for s in range(3)], axis=1)
    i = np.stack([((ins == s) * w[:, None]).sum(0) for s in range(2)], axis=1)
    return c, i


def _cat_logp(code, ins, pc, pi_) -> NDArray[np.float64]:
    lp = np.zeros(len(code))
    for s in range(3):
        lp += ((code == s) * np.log(pc[None, :, s])).sum(1)
    for s in range(2):
        lp += ((ins == s) * np.log(pi_[None, :, s])).sum(1)
    return lp


class _CategoricalBlock:
    """Alignment state (match / mismatch / deletion) and insertion flags."""

    def __init__(self, code_c, ins_c, code_n, ins_n) -> None:
        self.cc, self.ic, self.cn, self.in_ = code_c, ins_c, code_n, ins_n
        c, i = _cat_counts(code_c, ins_c)
        self.pc0 = (c + _CAT_PRIOR) / (c + _CAT_PRIOR).sum(1, keepdims=True)
        self.pi0 = (i + _CAT_PRIOR) / (i + _CAT_PRIOR).sum(1, keepdims=True)
        self.pc1, self.pi1 = self.pc0.copy(), self.pi0.copy()

    def logp0(self, ctrl: bool) -> NDArray[np.float64]:
        return _cat_logp(*((self.cc, self.ic) if ctrl else (self.cn, self.in_)), self.pc0, self.pi0)

    def logp1(self, ctrl: bool) -> NDArray[np.float64]:
        return _cat_logp(*((self.cc, self.ic) if ctrl else (self.cn, self.in_)), self.pc1, self.pi1)

    def mstep(self, r: NDArray[np.float64]) -> None:
        c, i = _cat_counts(self.cn, self.in_, w=r)
        self.pc1 = (c + _F1_CAT_PRIOR * self.pc0) / (c + _F1_CAT_PRIOR * self.pc0).sum(1, keepdims=True)
        self.pi1 = (i + _F1_CAT_PRIOR * self.pi0) / (i + _F1_CAT_PRIOR * self.pi0).sum(1, keepdims=True)


def _posterior(pi: float, l1: NDArray[np.float64], l0: NDArray[np.float64]) -> NDArray[np.float64]:
    return 1.0 / (1.0 + np.exp(np.clip(np.log1p(-pi) + l0 - np.log(pi) - l1, -50, 50)))


def _fit_mixture(blocks: list) -> tuple[float, float, NDArray[np.float64], NDArray[np.float64]]:
    """EM on the native reads; returns pi, LLR, native posteriors, control posteriors."""
    l0 = sum(b.logp0(False) for b in blocks)
    # Initialise responsibilities from outlyingness under f0.
    rank = np.argsort(np.argsort(-l0)) / max(len(l0) - 1, 1)
    r = np.clip(rank, 0.05, 0.95)
    pi = 0.2
    for b in blocks:
        b.mstep(r)
    prev = -np.inf
    for _ in range(_EM_MAX_ITER):
        l1 = sum(b.logp1(False) for b in blocks)
        a = np.log(pi) + l1
        ll = np.logaddexp(a, np.log1p(-pi) + l0)
        r = np.exp(a - ll)
        pi = float(np.clip(r.mean(), 1e-4, 1 - 1e-4))
        for b in blocks:
            b.mstep(r)
        tot = ll.sum()
        if tot - prev < _EM_TOL * abs(tot):
            break
        prev = tot
    l1 = sum(b.logp1(False) for b in blocks)
    ll = np.logaddexp(np.log(pi) + l1, np.log1p(-pi) + l0)
    llr = float(2.0 * (ll.sum() - l0.sum()))
    post_nat = _posterior(pi, l1, l0)
    l0c = sum(b.logp0(True) for b in blocks)
    l1c = sum(b.logp1(True) for b in blocks)
    return pi, llr, post_nat, _posterior(pi, l1c, l0c)


# ----------------------------------------------------------------------------- per site
def fit_site(norm: NormalisedFeatures, table: ReadFeatureTable, position: int) -> Optional[SiteFit]:
    """Fit the model at one 1-based position; ``None`` if too few reads."""
    sig = np.concatenate([
        _window(norm.mean, table, position, SIGNAL_HALF_WINDOW, np.nan),
        _window(norm.log_d2c, table, position, SIGNAL_HALF_WINDOW, np.nan),
    ], axis=1)
    code = _window(table.code, table, position, BASECALL_HALF_WINDOW, CODE_NONE).astype(np.int8)
    ins = _window(table.ins, table, position, BASECALL_HALF_WINDOW, 0).astype(np.int8)
    ins[code < 0] = -1
    qual = _window(norm.qual, table, position, BASECALL_HALF_WINDOW, np.nan)

    need = min(sig.shape[1], max(2, sig.shape[1] // 3))
    usable = (np.isfinite(sig).sum(1) >= need) & (code >= 0).any(1)
    rows = np.where(usable)[0]
    is_nat = table.is_native[rows]
    nat, ctl = rows[is_nat], rows[~is_nat]
    if len(nat) < MIN_NATIVE_READS or len(ctl) < MIN_CONTROL_READS:
        return None
    blocks = [
        _ContinuousBlock(sig[ctl], sig[nat]),
        _CategoricalBlock(code[ctl], ins[ctl], code[nat], ins[nat]),
        _ContinuousBlock(qual[ctl], qual[nat]),
    ]
    pi, llr, post_nat, post_ctl = _fit_mixture(blocks)
    order = np.concatenate([nat, ctl])
    return SiteFit(
        position=position, pi=pi, llr=max(llr, 0.0), rows=order,
        post=np.concatenate([post_nat, post_ctl]), n_native=len(nat), n_control=len(ctl),
    )


def score_contig(table: ReadFeatureTable, positions: Iterable[int]) -> dict[int, SiteFit]:
    """Fit every position that has enough reads."""
    norm = normalise_features(table)
    out: dict[int, SiteFit] = {}
    with np.errstate(all="ignore"):
        for p in positions:
            fit = fit_site(norm, table, int(p))
            if fit is not None:
                out[int(p)] = fit
    return out
