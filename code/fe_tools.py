"""fe_tools.py -- shared helpers: fixed-effects OLS with firm-clustered SE,
period/control builders, plotting style.  Needs only pandas/numpy/scipy."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

C_SMALL, C_LARGE = "#2a78d6", "#eb6834"      # validated 2-slot palette
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SHADE_COVID, SHADE_DURING, SHADE_SUST = "#d9d7d0", "#ecebe7", "#f5f4f1"


def stars(p):
    return "***" if p < .01 else "**" if p < .05 else "*" if p < .10 else ""


def safe_div(a, b, positive_den=True):
    b = b.where(b > 0) if positive_den else b.where(b != 0)
    return (a / b).replace([np.inf, -np.inf], np.nan)


class FEResult:
    def __init__(self, names, beta, V, nobs, G):
        self.params = pd.Series(beta, index=names)
        self.V = pd.DataFrame(V, index=names, columns=names)
        self.bse = pd.Series(np.sqrt(np.clip(np.diag(V), 0, None)), index=names)
        self.pvalues = pd.Series(
            2 * stats.t.sf(np.abs(self.params / self.bse), G - 1), index=names)
        self.nobs, self.G = nobs, G

    def wald(self, names):
        """Joint test that all `names` are zero (F with G-1 df)."""
        names = [n for n in names if n in self.params]
        b = self.params[names].values
        V = self.V.loc[names, names].values
        F = float(b @ np.linalg.pinv(V) @ b) / len(names)
        return float(stats.f.sf(F, len(names), self.G - 1))

    def lincom(self, names):
        """Sum of coefficients, its SE and p-value."""
        names = [n for n in names if n in self.params]
        w = np.ones(len(names))
        s = float(self.params[names].values @ w)
        se = float(np.sqrt(w @ self.V.loc[names, names].values @ w))
        return s, se, float(2 * stats.t.sf(abs(s) / se, self.G - 1))


def demean(M, groups, tol=1e-10, maxit=3000):
    M = M.copy()
    for _ in range(maxit):
        old = M.values.copy()
        for g in groups:
            M = M - M.groupby(g).transform("mean")
        if np.max(np.abs(M.values - old)) < tol:
            break
    return M


def fit(df, y, regs, extra=(), fe=("firm", "t"), cluster="firm"):
    """OLS of y on regs+extra, absorbing the FE columns in `fe`;
    CRV1 standard errors clustered by `cluster` (as Stata reghdfe)."""
    extra = [c for c in extra if c not in regs]
    d = df.dropna(subset=[y] + list(regs) + list(extra)).reset_index(drop=True)
    cols = list(regs) + [c for c in extra if d[c].std() > 0]
    Z = demean(d[[y] + cols].astype(float), [d[g].values for g in fe])
    yd, X = Z[y].values, Z[cols]
    keep = [c for c in cols if X[c].std() > 1e-9]
    _, Rm = np.linalg.qr(X[keep].values)
    dg = np.abs(np.diag(Rm))
    keep = [c for c, k in zip(keep, dg > 1e-8 * dg.max()) if k or c in regs]
    Xv = X[keep].values
    XtXi = np.linalg.pinv(Xv.T @ Xv)
    beta = XtXi @ Xv.T @ yd
    e = yd - Xv @ beta
    cl = pd.factorize(d[cluster])[0]
    G, n, k = cl.max() + 1, len(yd), len(keep)
    S = np.zeros((G, k))
    np.add.at(S, cl, Xv * e[:, None])
    V = XtXi @ (S.T @ S) @ XtXi * G / (G - 1) * (n - 1) / max(n - k, 1)
    return FEResult(keep, beta, V, n, G), d


def cell(m, r, dec=3):
    if r not in m.params:
        return "--"
    return f"{m.params[r]:.{dec}f}{stars(m.pvalues[r])} ({m.bse[r]:.{dec}f})"


def set_style(plt):
    plt.rcParams.update({
        "font.family": "serif", "font.size": 10, "axes.titlesize": 10.5,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
        "ytick.color": INK2, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 2,
        "savefig.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False})
