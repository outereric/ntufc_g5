# -*- coding: utf-8 -*-
"""共用統計函式（v2）。"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

NW_LAG = 4
B_BOOT = 5000
BLOCK = 3
MEDIATION_SEED = 20261205
RNG = np.random.default_rng(MEDIATION_SEED)
CONTROLS = ["logmc", "bm", "mom", "rev1m"]
IS = ("201301", "202012")
OOS = ("202101", "209912")
FULL = ("201301", "209912")


def sub(df, period):
    return df[(df["ym"] >= period[0]) & (df["ym"] <= period[1])]


def winsor_z(s):
    s = s.astype(float)
    if s.nunique() <= 4:                      # 二元／少數類別變數不縮尾（縮尾會把稀有的 1 壓成常數）
        sd = s.std()
        return (s - s.mean()) / sd if sd > 0 else s * np.nan
    lo, hi = s.quantile(0.01), s.quantile(0.99)
    s = s.clip(lo, hi)
    sd = s.std()
    return (s - s.mean()) / sd if sd > 0 else s * np.nan


def rank_z(s):
    r = s.rank(pct=True)
    sd = r.std()
    return (r - r.mean()) / sd if sd > 0 else r * np.nan


def nw(series, lag=NW_LAG):
    s = pd.Series(series).dropna()
    if len(s) < 12:
        return dict(mean=np.nan, se=np.nan, t=np.nan, p=np.nan, n=len(s))
    r = sm.OLS(s.values, np.ones(len(s))).fit(cov_type="HAC", cov_kwds={"maxlags": lag})
    return dict(mean=float(s.mean()), se=float(r.bse[0]), t=float(r.tvalues[0]), p=float(r.pvalues[0]), n=int(len(s)))


def block_boot_means(mat, B=B_BOOT, block=BLOCK, rng=None):
    rng = RNG if rng is None else rng
    T = mat.shape[0]
    nb = int(np.ceil(T / block))
    starts = rng.integers(0, T - block + 1, size=(B, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(B, -1)[:, :T]
    return mat[idx].mean(axis=1)


def month_design(g, xcol, mcol, ycol, controls, ind_fe=True, mx="wz", xx="wz", extra_dummies=(), date_fe=False):
    cols = [xcol, mcol] + list(controls)
    d = g[[*cols, ycol, "ind", "d1", *extra_dummies]].dropna()
    if len(d) < 100:
        return None
    tf = {"wz": winsor_z, "rank": rank_z}
    Z = pd.DataFrame({c: winsor_z(d[c]) for c in controls}, index=d.index)
    Z[xcol] = tf[xx](d[xcol])
    Z[mcol] = tf[mx](d[mcol])
    Z = Z.dropna()
    d = d.loc[Z.index]
    if len(d) < 100:
        return None
    parts = [np.ones((len(d), 1)), Z[list(controls)].to_numpy()]
    for e in extra_dummies:
        parts.append(d[[e]].to_numpy(float))
    if ind_fe:
        parts.append(pd.get_dummies(d["ind"], drop_first=True, dtype=float).to_numpy())
    if date_fe:                                # 公布後第一個交易日的日期固定效果（控制公布時點）
        parts.append(pd.get_dummies(d["d1"], drop_first=True, dtype=float).to_numpy())
    W = np.hstack(parts)
    return d[ycol].to_numpy(float), Z[xcol].to_numpy(), Z[mcol].to_numpy(), W, d.index


def ols(y, Xm):
    return np.linalg.lstsq(Xm, y, rcond=None)[0]


def monthly_mediation(df, xcol, mcol, ycol, controls=CONTROLS, ind_fe=True, mx="wz", xx="wz", interact=False,
                      extra_dummies=(), yscale=False, date_fe=False):
    rows = []
    for ym, g in df.groupby("ym"):
        r = month_design(g, xcol, mcol, ycol, controls, ind_fe, mx, xx, extra_dummies, date_fe)
        if r is None:
            continue
        y, x, m, W, _ = r
        if yscale:
            y = (y - y.mean()) / y.std()
        c = ols(y, np.column_stack([x, W]))[0]
        a = ols(m, np.column_stack([x, W]))[0]
        bb = ols(y, np.column_stack([x, m, W]))
        row = dict(ym=ym, n=len(y), c=c, a=a, b=bb[1], cp=bb[0], ind=c - bb[0], ab=a * bb[1])
        if interact:
            bi = ols(y, np.column_stack([x, m, x * m, W]))
            row.update(int_cp=bi[0], int_b=bi[1], int_xm=bi[2])
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(mon, lag=NW_LAG, boot=True, *, rng=None):
    out = {"months": int(len(mon)), "avg_n": float(mon["n"].mean()) if len(mon) else np.nan}
    for k in ("c", "a", "b", "cp", "ind") + (("int_xm", "int_b", "int_cp") if "int_xm" in mon else ()):
        out[k] = nw(mon[k], lag)
    out["identity_maxdiff"] = float((mon["ind"] - mon["ab"]).abs().max()) if len(mon) else np.nan
    a_, b_ = out["a"], out["b"]
    if np.isfinite(a_.get("se", np.nan)):
        ab = a_["mean"] * b_["mean"]
        se = np.sqrt(b_["mean"] ** 2 * a_["se"] ** 2 + a_["mean"] ** 2 * b_["se"] ** 2)
        out["sobel"] = dict(ab=ab, z=ab / se if se > 0 else np.nan, p=2 * stats.norm.sf(abs(ab / se)) if se > 0 else np.nan)
    if boot and len(mon) >= 24:
        bm = block_boot_means(mon[["a", "b", "ind", "c"]].to_numpy(), rng=rng)
        prop = bm[:, 2] / bm[:, 3]
        out["boot"] = dict(
            ind_ci=[float(np.percentile(bm[:, 2], 2.5)), float(np.percentile(bm[:, 2], 97.5))],
            ind_ci90=[float(np.percentile(bm[:, 2], 5)), float(np.percentile(bm[:, 2], 95))],
            prop_ci=[float(np.percentile(prop, 2.5)), float(np.percentile(prop, 97.5))],
            ind_p=float(min(1.0, 2 * min((bm[:, 2] <= 0).mean(), (bm[:, 2] >= 0).mean()))),
        )
    c = out["c"]["mean"]
    out["prop_mediated"] = float(out["ind"]["mean"] / c) if c and np.isfinite(c) else np.nan
    return out


def holm(pdict):
    items = sorted(pdict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj


def bh(pvals):
    p = np.asarray(pvals, float)
    ok = np.isfinite(p)
    n = ok.sum()
    q = np.full(len(p), np.nan)
    order = np.argsort(np.where(ok, p, np.inf))
    prev = 1.0
    for rank in range(n, 0, -1):
        i = order[rank - 1]
        prev = min(prev, p[i] * n / rank)
        q[i] = prev
    return q


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o
