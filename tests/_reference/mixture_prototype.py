# Research prototype of the single-molecule model, vendored unchanged (apart
# from this header) as the reference for tests/test_single_molecule.py.
# Source: baleen-paper/improve/readlevel/mixture.py (2026-11).  Not part of
# the package.
"""Single-molecule two-component model per site: signal + base-calling evidence.

For a site p, every read r has
  * signal features s_r: event mean current and log dwell at the k-mer centres p-w .. p+w (w = k // 2), i.e. all
    k-mers that contain base p,
  * base-calling features b_r: alignment state at bases p-1, p, p+1 (match / mismatch / deletion), insertion
    after those bases, and their base qualities.
Unmodified reads follow f0, estimated from the control reads (multivariate t on the continuous blocks,
categorical rates with pseudocounts). Modified reads follow f1: the signal block is f0 shifted by delta with
covariance scaled by lambda >= 1; the categorical rates are free (Dirichlet prior centred on f0). Native reads
are a mixture (1 - pi) f0 + pi f1, fitted by EM. Outputs per read: posterior P(modified) and the likelihood ratio
f1 / f0; per site: pi (stoichiometry) and the log-likelihood ratio against pi = 0.
Control reads get out-of-sample scores by 2-fold cross-fitting (f0 from one half, scored on the other).
"""
import numpy as np
from scipy.special import gammaln, logsumexp

NU = 4.0


# ----------------------------------------------------------------------------- features
def window(k):
    return k // 2


def signal_block(z, p, w, use=("mean", "dwell")):
    j = np.arange(p - 1 - w, p + w)
    ok = (j >= 0) & (j < z["ev_mean"].shape[1])
    cols = []
    for u in use:
        a = np.full((z["ev_mean"].shape[0], len(j)), np.nan, dtype=np.float64)
        src = z[{"mean": "ev_mean", "dwell": "ev_dwell", "sd": "ev_sd", "dtw": "d2c_bm5", "dtwraw": "d2c_raw",
                 "hmm": "hmm", "knn": "knn", "dtwadj": "d2c_raw_adj", "dtwbm5adj": "d2c_bm5_adj"}[u]]
        a[:, ok] = src[:, j[ok]]
        if u in ("hmm", "knn"):
            a = np.log(np.clip(a, 1e-4, 1 - 1e-4) / (1 - np.clip(a, 1e-4, 1 - 1e-4)))
        if u in ("dwell", "sd", "dtw", "dtwraw", "dtwadj", "dtwbm5adj"):
            a = np.log(np.maximum(a, 1e-3))
        cols.append(a)
    return np.concatenate(cols, axis=1)


def basecall_block(z, p, w_err=1):
    """Categorical codes [R, m] in {0 match, 1 mismatch, 2 deletion, -1 missing}, insertion flags [R, m] and
    qualities [R, m] (NaN if missing) at bases p-w_err .. p+w_err."""
    L = z["code"].shape[1]
    j = np.arange(p - 1 - w_err, p + w_err)
    R = z["code"].shape[0]
    code = np.full((R, len(j)), -1, dtype=np.int8)
    ins = np.full((R, len(j)), -1, dtype=np.int8)
    q = np.full((R, len(j)), np.nan)
    ok = (j >= 0) & (j < L)
    code[:, ok] = z["code"][:, j[ok]]
    cov = code >= 0
    ins[:, ok] = np.where(cov[:, ok], z["ins"][:, j[ok]], -1)
    qq = z["qual"][:, j[ok]].astype(float)
    qq[qq == 255] = np.nan
    q[:, ok] = qq
    return code, ins, q


# ----------------------------------------------------------------------------- multivariate t with missing data
def _t_logpdf(X, mu, S, nu=NU):
    """log density of rows of X (NaN = missing, marginalised) under t(mu, S, nu); also squared Mahalanobis."""
    n, d = X.shape
    out = np.full(n, 0.0)
    maha = np.full(n, 0.0)
    nobs = np.zeros(n, dtype=int)
    M = np.isfinite(X)
    if d == 0:
        return out, maha, nobs
    keys = np.packbits(M, axis=1)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.ravel()
    for g in np.unique(inv):
        rows = np.where(inv == g)[0]
        o = M[rows[0]]
        k = int(o.sum())
        nobs[rows] = k
        if k == 0:
            continue
        So = S[np.ix_(o, o)]
        try:
            Lc = np.linalg.cholesky(So)
        except np.linalg.LinAlgError:
            Lc = np.linalg.cholesky(So + 1e-6 * np.eye(k))
        D = X[np.ix_(rows, np.where(o)[0])] - mu[o]
        sol = np.linalg.solve(Lc, D.T)
        m2 = (sol ** 2).sum(0)
        logdet = 2 * np.log(np.diag(Lc)).sum()
        out[rows] = (gammaln((nu + k) / 2) - gammaln(nu / 2) - 0.5 * k * np.log(nu * np.pi) - 0.5 * logdet
                     - 0.5 * (nu + k) * np.log1p(m2 / nu))
        maha[rows] = m2
    return out, maha, nobs


def _impute(X, mu):
    Y = X.copy()
    m = ~np.isfinite(Y)
    Y[m] = np.broadcast_to(mu, Y.shape)[m]
    return Y


def fit_t(X, w=None, n_iter=20, shrink=0.2, nu=NU):
    """Robust location/scatter (multivariate t EM, missing values imputed by the current mean)."""
    n, d = X.shape
    w = np.ones(n) if w is None else w
    mu = np.nanmedian(X, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    Y = _impute(X, mu)
    S = np.cov(Y.T, aweights=w) if n > 2 else np.eye(d)
    S = np.atleast_2d(S)
    for _ in range(n_iter):
        S = (1 - shrink) * S + shrink * np.diag(np.diag(S)) + 1e-6 * np.eye(d)
        _, m2, k = _t_logpdf(X, mu, S, nu)
        u = (nu + k) / (nu + m2) * w
        mu = (u[:, None] * Y).sum(0) / u.sum()
        Y = _impute(X, mu)
        D = Y - mu
        S = (u[:, None, None] * D[:, :, None] * D[:, None, :]).sum(0) / w.sum()
    S = (1 - shrink) * S + shrink * np.diag(np.diag(S)) + 1e-6 * np.eye(d)
    return mu, S


# ----------------------------------------------------------------------------- categorical block
def cat_counts(code, ins, w=None):
    """Per base: counts of match/mismatch/deletion [m, 3] and insertion yes/no [m, 2]."""
    w = np.ones(len(code)) if w is None else w
    c = np.stack([((code == s) * w[:, None]).sum(0) for s in range(3)], axis=1)
    i = np.stack([((ins == s) * w[:, None]).sum(0) for s in range(2)], axis=1)
    return c, i


def cat_logp(code, ins, pc, pi_):
    """log P(code, ins) per read for categorical rates pc [m, 3], pi_ [m, 2] (missing entries contribute 0)."""
    lp = np.zeros(len(code))
    for s in range(3):
        lp += ((code == s) * np.log(pc[None, :, s])).sum(1)
    for s in range(2):
        lp += ((ins == s) * np.log(pi_[None, :, s])).sum(1)
    return lp


# ----------------------------------------------------------------------------- the model
class Block:
    """One evidence block: 'sig' (t on signal features), 'qual' (t on base qualities), 'cat' (categorical)."""

    def __init__(self, kind, data):
        self.kind, self.data = kind, data

    def subset(self, idx):
        if self.kind == "cat":
            return Block("cat", (self.data[0][idx], self.data[1][idx]))
        return Block(self.kind, self.data[idx])

    def fit0(self, prior=1.0):
        if self.kind == "cat":
            c, i = cat_counts(*self.data)
            self.pc0 = (c + prior) / (c + prior).sum(1, keepdims=True)
            self.pi0 = (i + prior) / (i + prior).sum(1, keepdims=True)
        else:
            X = self.data
            keep = np.isfinite(X).any(0)
            self.keep = keep
            self.mu0, self.S0 = fit_t(X[:, keep]) if keep.any() else (np.zeros(0), np.zeros((0, 0)))
        return self

    def logp0(self, other):
        if self.kind == "cat":
            return cat_logp(*other.data, self.pc0, self.pi0)
        return _t_logpdf(other.data[:, self.keep], self.mu0, self.S0)[0]

    # modified component -------------------------------------------------------
    def init1(self):
        if self.kind == "cat":
            self.pc1, self.pi1 = self.pc0.copy(), self.pi0.copy()
        else:
            self.delta = np.zeros(self.keep.sum())
            self.lam = 1.0

    def logp1(self, other):
        if self.kind == "cat":
            return cat_logp(*other.data, self.pc1, self.pi1)
        return _t_logpdf(other.data[:, self.keep], self.mu0 + self.delta, self.lam * self.S0)[0]

    def mstep1(self, nat, r, m_prior=10.0):
        if self.kind == "cat":
            c, i = cat_counts(*nat.data, w=r)
            self.pc1 = (c + m_prior * self.pc0) / (c + m_prior * self.pc0).sum(1, keepdims=True)
            self.pi1 = (i + m_prior * self.pi0) / (i + m_prior * self.pi0).sum(1, keepdims=True)
            return
        X = nat.data[:, self.keep]
        mu1, S1 = self.mu0 + self.delta, self.lam * self.S0
        _, m2, k = _t_logpdf(X, mu1, S1)
        u = r * (NU + k) / (NU + m2)
        if u.sum() < 1e-6:
            return
        Y = _impute(X, mu1)
        self.delta = (u[:, None] * (Y - self.mu0)).sum(0) / (u.sum() + 1.0)  # weak shrinkage towards 0
        _, m2b, k = _t_logpdf(X, self.mu0 + self.delta, self.S0)
        kk = np.maximum(k, 1)
        self.lam = float(np.clip((u * m2b / kk).sum() / max(r.sum(), 1e-6), 1.0, 9.0))


def fit_mixture(blocks_ctrl, blocks_nat, n_iter=50, pi_init=0.2, tol=1e-6):
    """f0 from control blocks, EM on native blocks. Returns fitted blocks, pi, per-read log f0/f1 (native)."""
    for b in blocks_ctrl:
        b.fit0()
        b.init1()
    l0 = sum(b.logp0(n) for b, n in zip(blocks_ctrl, blocks_nat))
    # initialise responsibilities from outlyingness under f0 (top reads)
    rk = np.argsort(np.argsort(-l0)) / max(len(l0) - 1, 1)
    r = np.clip(rk, 0.05, 0.95)
    pi = pi_init
    for b, n in zip(blocks_ctrl, blocks_nat):
        b.mstep1(n, r)
    prev = -np.inf
    for _ in range(n_iter):
        l1 = sum(b.logp1(n) for b, n in zip(blocks_ctrl, blocks_nat))
        a = np.log(pi) + l1
        c = np.log1p(-pi) + l0
        ll = np.logaddexp(a, c)
        r = np.exp(a - ll)
        pi = float(np.clip(r.mean(), 1e-4, 1 - 1e-4))
        for b, n in zip(blocks_ctrl, blocks_nat):
            b.mstep1(n, r)
        tot = ll.sum()
        if tot - prev < tol * abs(tot):
            break
        prev = tot
    l1 = sum(b.logp1(n) for b, n in zip(blocks_ctrl, blocks_nat))
    ll = np.logaddexp(np.log(pi) + l1, np.log1p(-pi) + l0)
    return dict(pi=pi, llr=float(2 * (ll.sum() - l0.sum())), l0=l0, l1=l1)


def posterior(pi, l1, l0):
    return 1.0 / (1.0 + np.exp(np.clip(np.log1p(-pi) + l0 - np.log(pi) - l1, -50, 50)))


def score_site(blocks, is_native, n_folds=2, seed=0, crossfit_native=False, site_fit="crossfit"):
    """Cross-fitted model. blocks: list of Block over all reads covering the site.
    Control reads are always scored out-of-sample (f0 fitted on the other folds). With crossfit_native the
    native reads are too (f1 / pi fitted on the other native folds); otherwise native reads get the in-sample EM
    posterior averaged over the control folds. Site pi / llr always use all native reads.
    Returns pi, llr, per-read posterior and log LR (f1/f0) for every read (NaN if not scored)."""
    nat = np.where(is_native)[0]
    ctl = np.where(~is_native)[0]
    R = len(is_native)
    post = np.full(R, np.nan)
    lr = np.full(R, np.nan)
    if len(nat) < 5 or len(ctl) < 2 * 5:
        return dict(pi=np.nan, llr=np.nan, post=post, lr=lr)
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(ctl), n_folds)
    nfolds = np.array_split(rng.permutation(nat), n_folds)
    pis, llrs = [], []
    post_n, lr_n = np.zeros(len(nat)), np.zeros(len(nat))
    pos_in_nat = {r: i for i, r in enumerate(nat)}
    for f in range(n_folds):
        train = np.concatenate([folds[g] for g in range(n_folds) if g != f])
        test = folds[f]
        bc = [b.subset(train) for b in blocks]
        bn = [b.subset(nat) for b in blocks]
        res = fit_mixture(bc, bn)
        pis.append(res["pi"])
        llrs.append(res["llr"])
        if not crossfit_native:
            post_n += posterior(res["pi"], res["l1"], res["l0"]) / n_folds
            lr_n += (res["l1"] - res["l0"]) / n_folds
        bt = [b.subset(test) for b in blocks]
        if crossfit_native:
            # f1 / pi from the other native folds; score this native fold and this control fold
            ntr = np.concatenate([nfolds[g] for g in range(n_folds) if g != f])
            nte = nfolds[f]
            bc2 = [b.subset(train) for b in blocks]
            res2 = fit_mixture(bc2, [b.subset(ntr) for b in blocks])
            for rows_, tgt in ((nte, "nat"), (test, "ctl")):
                bb = [b.subset(rows_) for b in blocks]
                l0t = sum(b0.logp0(t) for b0, t in zip(bc2, bb))
                l1t = sum(b0.logp1(t) for b0, t in zip(bc2, bb))
                if tgt == "nat":
                    idx = np.array([pos_in_nat[r] for r in rows_])
                    post_n[idx] = posterior(res2["pi"], l1t, l0t)
                    lr_n[idx] = l1t - l0t
                else:
                    post[rows_] = posterior(res2["pi"], l1t, l0t)
                    lr[rows_] = l1t - l0t
            continue
        l0t = sum(b0.logp0(t) for b0, t in zip(bc, bt))
        l1t = sum(b0.logp1(t) for b0, t in zip(bc, bt))
        post[test] = posterior(res["pi"], l1t, l0t)
        lr[test] = l1t - l0t
    post[nat], lr[nat] = post_n, lr_n
    if site_fit == "full":
        full = fit_mixture([b.subset(ctl) for b in blocks], [b.subset(nat) for b in blocks])
        return dict(pi=full["pi"], llr=full["llr"], post=post, lr=lr)
    return dict(pi=float(np.mean(pis)), llr=float(np.mean(llrs)), post=post, lr=lr)


def normalise(z):
    """Remove per-read global effects: current offset and translocation speed relative to the control medians
    (over the whole contig), and each read's median base quality. Returns a new dict."""
    z = dict(z)
    ctrl = ~z["is_native"]
    z0_dwell = z["ev_dwell"].astype(np.float64)
    for key, tf in (("ev_mean", lambda a: a), ("ev_dwell", lambda a: np.log(np.maximum(a, 1e-3)))):
        a = tf(z[key].astype(np.float64))
        med = np.nanmedian(a[ctrl], axis=0)
        off = np.nanmedian(a - med[None, :], axis=1)
        off = np.where(np.isfinite(off), off, 0.0)
        a = a - off[:, None]
        z[key] = a if key == "ev_mean" else np.exp(a)
    # DTW distance with the translocation-speed confound removed: per position, regress log distance on the log
    # dwell summed over the padded window (p-1..p+1) using control reads; keep the residual
    if "d2c_raw" in z:
        dw = np.log(np.maximum(z0_dwell, 1e-3))
        pad = np.full((dw.shape[0], 1), np.nan)
        e = np.exp(dw)
        win = np.log(np.nansum(np.stack([np.hstack([pad, e[:, :-1]]), e, np.hstack([e[:, 1:], pad])]), axis=0) + 1e-3)
        for key, new_key in (("d2c_raw", "d2c_raw_adj"), ("d2c_bm5", "d2c_bm5_adj")):
            y = np.log(np.maximum(z[key].astype(np.float64), 1e-6))
            y[~np.isfinite(z[key])] = np.nan
            out = np.full_like(y, np.nan)
            for j in range(y.shape[1]):
                ok = np.isfinite(y[:, j]) & np.isfinite(win[:, j])
                c = ok & ctrl
                if c.sum() < 5:
                    continue
                b = np.polyfit(win[c, j], y[c, j], 1)
                out[ok, j] = y[ok, j] - np.polyval(b, win[ok, j])
            z[new_key] = np.exp(out)
    q = z["qual"].astype(np.float64)
    q[q == 255] = np.nan
    qm = np.nanmedian(q, axis=1)
    q = q - np.where(np.isfinite(qm), qm, 0.0)[:, None] + 20.0
    z["qual"] = np.where(np.isfinite(q), np.clip(q, 0, 254), 255).astype(np.uint8)
    return z


def make_blocks(z, p, k, kinds, sig_use=("mean", "dwell"), w_err=1, w_sig=None):
    """kinds: subset of {'sig', 'cat', 'qual'}; returns (blocks, rows) restricted to reads with signal or BAM
    coverage at base p. w_sig: signal half-window (default k // 2, i.e. every k-mer containing base p)."""
    w = window(k) if w_sig is None else w_sig
    S = signal_block(z, p, w, sig_use)
    code, ins, q = basecall_block(z, p, w_err)
    has_sig = np.isfinite(S).sum(1) >= min(S.shape[1], max(2, S.shape[1] // 3))
    has_bam = (code >= 0).any(1)
    rows = np.where(has_sig & has_bam)[0]
    out = []
    if "sig" in kinds:
        out.append(Block("sig", S[rows]))
    if "cat" in kinds:
        out.append(Block("cat", (code[rows], ins[rows])))
    if "qual" in kinds:
        out.append(Block("qual", q[rows]))
    return out, rows
