# -*- coding: utf-8 -*-
"""建事件表 v2（第一輪紅隊後）。每列 = 一家公司 × 一個營收月份。輸出 out/events_v2.parquet。

相對 v1 的修正（見 ANALYSIS_PLAN.md 第 9 節變更紀錄）：
- X：歷史 12 個月的 YoY 只採用「該月公布日早於本次公布日 A」者（TEJ 存了更正後的數字與更正日期）
- 法人資料最後一天之後的日子設為缺漏（不是 0）
- 設計 L 的報酬控制改用 d−31→d−11（v1 的 d−21→d−1 涵蓋 M_pre 與 Y_pre，屬壞控制）
- 新增：M 的多種定義、同期設計（d6–d25）、公布日當天起算設計、下一次公布前截斷的報酬、漲跌停旗標、
  市場調整報酬、流通股數版買超
"""
import os
import numpy as np
import pandas as pd
import pyarrow.dataset as ds

DATA = os.environ.get("NTUFC5_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ntufc5_data"))   # 用環境變數 NTUFC5_DATA 指定資料夾
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT, exist_ok=True)

PX_START = "20110101"
YM_START = "201201"
EXCL_IND = {"17", "91"}
CODE_RE = r"[1-9]\d{3}"
MAX_LAG_DAYS = 40
HIST = 120
HIST_ALT = 30


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- 股價
px = ds.dataset(os.path.join(DATA, "adj_price.parquet")).to_table(
    columns=["公司簡稱", "年月日", "開盤價(元)", "收盤價(元)", "成交量(千股)", "市值(百萬元)", "流通在外股數(千股)",
             "市場別", "TSE 產業別", "漲跌停"],
    filter=ds.field("年月日") >= PX_START).to_pandas()
px = px[px["公司簡稱"].str.fullmatch(CODE_RE)]
px = px[px["市場別"].isin(["TSE", "OTC"])]
px["date"] = pd.to_datetime(px["年月日"], format="%Y%m%d")
px = px.drop(columns="年月日").rename(columns={"公司簡稱": "code"})
log("price rows", len(px), "codes", px["code"].nunique())
cal = pd.DatetimeIndex(np.sort(px["date"].unique()))
codes = np.sort(px["code"].unique())
T = len(cal)
log("calendar", cal[0].date(), cal[-1].date(), T, "days")


def wide(df, col, dtype="float32"):
    w = df.drop_duplicates(["date", "code"], keep="last").pivot(index="date", columns="code", values=col)
    return w.reindex(index=cal, columns=codes).astype(dtype)


O = wide(px, "開盤價(元)")
C = wide(px, "收盤價(元)")
V = wide(px, "成交量(千股)")
MC = wide(px, "市值(百萬元)")
SH = wide(px, "流通在外股數(千股)")
px["limup"] = (px["漲跌停"] == "+").astype("float32")
LIMUP = wide(px, "limup").fillna(0).to_numpy() > 0      # TEJ 漲跌停欄只標漲停
fin_codes = set(px.loc[px["TSE 產業別"].isin(EXCL_IND), "code"].unique())
mkt_ind = px[["code", "date", "市場別", "TSE 產業別"]].copy()
del px

O = O.where(O > 0)
C = C.where(C > 0)
Cf = C.ffill()
traded = C.notna()

# 日報酬（漲跌停旗標、市場等權指數）
R1 = (C / Cf.shift(1) - 1)                   # 今天有收盤才有報酬；前一天停牌則跨停牌期
R1 = R1.where(R1.abs() < 0.5)
limit_thr = np.where(cal < pd.Timestamp("2015-06-01"), 0.065, 0.095)   # 漲跌幅 7% → 10%（2015-06-01）
LIM = LIMUP | (R1.to_numpy() <= -limit_thr[:, None])   # 漲停用 TEJ 旗標；跌停用跌幅規則（TEJ 沒有標）
nonfin = [c not in fin_codes for c in codes]
mkt_ret = R1.loc[:, nonfin].mean(axis=1).fillna(0).to_numpy()
MKT = np.cumprod(1 + mkt_ret)                # 股票池（非金融）等權指數，以收盤計
del R1

# ---------------------------------------------------------------- 法人
ii = ds.dataset(os.path.join(DATA, "insti_invest.parquet")).to_table(
    columns=["公司簡稱", "年月日", "外資買賣超(張)", "投信買賣超(張)", "自營買賣超(張)"],
    filter=ds.field("年月日") >= PX_START).to_pandas()
ii = ii[ii["公司簡稱"].isin(set(codes))]
ii["date"] = pd.to_datetime(ii["年月日"], format="%Y%m%d")
ii = ii.rename(columns={"公司簡稱": "code"})
# 法人資料最後一天：當天有資料的股票數 ≥ 中位數一半的最後日期
cnt = ii.groupby("date")["code"].size()
last_insti = cnt[cnt >= cnt.median() * 0.5].index.max()
log("last institutional date", last_insti.date())
after = cal > last_insti
NET = {}
for k, col in (("F", "外資買賣超(張)"), ("T", "投信買賣超(張)"), ("D", "自營買賣超(張)")):
    w = wide(ii, col)
    w = w.where(traded, 0).fillna(0)
    w.loc[after] = np.nan
    NET[k] = w
del ii

ADV20 = V.rolling(20, min_periods=10).mean().shift(1)
ADV20 = ADV20.where(ADV20 > 0)
SHL = SH.shift(1).where(SH.shift(1) > 0)     # 前一日流通股數（千股）
S = {k: (NET[k] / ADV20).astype("float32") for k in NET}
SHR = {k: (NET[k] / SHL).astype("float32") for k in NET}    # 淨買超 ÷ 流通股數（張 = 千股）
del NET


def roll_sum(m, n):
    return m.rolling(n, min_periods=n).sum()


def hist_stats(R, n_hist):
    mp = max(n_hist // 2, 10)
    return (R.rolling(n_hist, min_periods=mp).mean().to_numpy(np.float32),
            R.rolling(n_hist, min_periods=mp).std().to_numpy(np.float32))


WIN = {}
for L, Hs in ((5, (HIST, HIST_ALT)), (10, (HIST,)), (20, (HIST,))):
    for k in S:
        R = roll_sum(S[k], L)
        for H in Hs:
            mu, sd = hist_stats(R, H)
            WIN[(L, k, H)] = (R.to_numpy(np.float32), mu, sd)
SHW = {k: roll_sum(SHR[k], 5).to_numpy(np.float32) for k in SHR}
del S, SHR
log("strength windows done")

# ---------------------------------------------------------------- 月營收與 X
mr = pd.read_parquet(os.path.join(DATA, "month_rev.parquet"),
                     columns=["公司簡稱", "年月", "營收發布日", "單月營收成長率％", "去年單月營收(千元)", "TSE 產業別"])
mr = mr.rename(columns={"公司簡稱": "code", "年月": "ym", "營收發布日": "ann", "單月營收成長率％": "yoy",
                        "去年單月營收(千元)": "rev_ly", "TSE 產業別": "ind_mr"})
mr = mr[mr["code"].str.fullmatch(CODE_RE) & (mr["ym"] >= YM_START)]
mr.loc[~(mr["rev_ly"] > 0), "yoy"] = np.nan
mr = mr.drop_duplicates(["code", "ym"], keep="last")
mr["mend"] = pd.to_datetime(mr["ym"] + "01", format="%Y%m%d") + pd.offsets.MonthEnd(0)
mi = mkt_ind.sort_values("date")
mr = mr.sort_values("mend")
mr = pd.merge_asof(mr, mi.rename(columns={"date": "pxdate"}), left_on="mend", right_on="pxdate",
                   by="code", direction="backward")
mr["stale"] = (mr["mend"] - mr["pxdate"]).dt.days > 10
mr["ind"] = mr["TSE 產業別"].fillna(mr["ind_mr"])
mr["in_univ"] = mr["市場別"].isin(["TSE", "OTC"]) & ~mr["stale"] & ~mr["ind"].isin(EXCL_IND) & mr["ind"].notna()


def winsor(s, lo=0.01, hi=0.99):
    q = s.quantile([lo, hi])
    return s.clip(q.iloc[0], q.iloc[1])


mr["yoy_w"] = np.nan
u = mr["in_univ"]
mr.loc[u, "yoy_w"] = mr[u].groupby("ym")["yoy"].transform(winsor)
mr["ymp"] = pd.to_datetime(mr["ym"] + "01", format="%Y%m%d").dt.to_period("M")
pr = pd.period_range(mr["ymp"].min(), mr["ymp"].max(), freq="M", name="ymp")
G = mr.set_index(["code", "ymp"])["yoy_w"].unstack("ymp").reindex(columns=pr)
AN = mr.set_index(["code", "ymp"])["ann"].unstack("ymp").reindex(index=G.index, columns=pr)
g, an = G.to_numpy(float), AN.to_numpy(float)
# v1：過去 12 個月（不管公布日）
past = G.T.shift(1)
X1 = ((G - past.rolling(12, min_periods=6).mean().T) / past.rolling(12, min_periods=6).std().T.where(lambda s: s > 0))
# v2：只用公布日早於本月公布日者（歷史月公布日缺漏＝2013 以前，視為早已公布）
nC, nP = g.shape
stack = np.full((12, nC, nP), np.nan)
n_masked = 0
masked_cnt = np.zeros_like(g)
for l in range(1, 13):
    yl = np.full_like(g, np.nan)
    al = np.full_like(an, np.nan)
    yl[:, l:] = g[:, :-l]
    al[:, l:] = an[:, :-l]
    bad = np.isfinite(al) & np.isfinite(an) & (al >= an)
    n_masked += int((bad & np.isfinite(yl)).sum())
    masked_cnt += (bad & np.isfinite(yl))
    yl[bad] = np.nan
    stack[l - 1] = yl
cntv = np.isfinite(stack).sum(axis=0)
mu = np.nanmean(stack, axis=0)
sd = np.nanstd(stack, axis=0, ddof=1)
X2 = (g - mu) / np.where(sd > 0, sd, np.nan)
X2[cntv < 6] = np.nan
log("history YoY masked by announcement-date rule:", n_masked)
X1s = X1.stack().rename("X_v1").reset_index()
X2s = pd.DataFrame(X2, index=G.index, columns=pr).stack().rename("X").reset_index()
HR = pd.DataFrame(masked_cnt, index=G.index, columns=pr).stack().rename("hist_restated").reset_index()
mr = mr.merge(X1s, on=["code", "ymp"], how="left").merge(X2s, on=["code", "ymp"], how="left").merge(HR, on=["code", "ymp"], how="left")

# 下一次公布日（同公司、下一個營收月份）
mr = mr.sort_values(["code", "ymp"])
nxt = mr.groupby("code")[["ymp", "ann"]].shift(-1)
mr["next_ann"] = np.where(nxt["ymp"] == mr["ymp"] + 1, nxt["ann"], np.nan)

ev = mr[mr["in_univ"] & (mr["ym"] >= "201301")].copy()
ev["A"] = pd.to_datetime(ev["ann"].astype("Int64").astype(str), format="%Y%m%d", errors="coerce")
ev["A_next"] = pd.to_datetime(pd.Series(ev["next_ann"]).astype("Int64").astype(str), format="%Y%m%d", errors="coerce")
ev["lag"] = (ev["A"] - ev["mend"]).dt.days
n0 = len(ev)
ev = ev[ev["A"].notna() & (ev["lag"] >= 1) & (ev["lag"] <= MAX_LAG_DAYS)]
log(f"events in univ 2013+: {n0}, valid A: {len(ev)}")

# ---------------------------------------------------------------- 事件索引
cal_np = cal.to_numpy()
ev["i1"] = np.searchsorted(cal_np, ev["A"].to_numpy(), side="right")      # d1
ev["i0"] = np.searchsorted(cal_np, ev["A"].to_numpy(), side="left")       # 公布當天或之後第一個交易日
ev["p"] = ev["i0"] - 1                                                     # d−1
ev["ime"] = np.searchsorted(cal_np, ev["mend"].to_numpy(), side="right") - 1
nA = ev["A_next"].to_numpy()
inx = np.where(pd.isna(nA), 10 ** 9, np.searchsorted(cal_np, np.where(pd.isna(nA), cal_np[-1], nA), side="left") - 1)
ev["inx"] = inx                                                            # 下一次公布前最後一個交易日
col_ix = {c: j for j, c in enumerate(codes)}
ev["j"] = ev["code"].map(col_ix)
ev = ev[ev["j"].notna()].copy()
ev["j"] = ev["j"].astype(int)
i1, i0, p, ime, j, inx = (ev[c].to_numpy() for c in ("i1", "i0", "p", "ime", "j", "inx"))


def at(mat, rows, cols=None):
    a = mat.to_numpy() if hasattr(mat, "to_numpy") else mat
    cols = j if cols is None else cols
    rows = np.asarray(rows)
    ok = (rows >= 0) & (rows < T)
    out = np.full(len(rows), np.nan)
    if a.ndim == 1:
        out[ok] = a[rows[ok]]
    else:
        out[ok] = a[rows[ok], cols[ok]]
    return out


Oa, Ca = O.to_numpy(), Cf.to_numpy()


def roc(r0, r1_):          # 開盤 r0 → 收盤 r1
    out = at(Ca, r1_) / at(Oa, r0) - 1
    out[np.asarray(r1_) >= T] = np.nan
    return out


def rcc(r0, r1_):          # 收盤 r0 → 收盤 r1
    out = at(Ca, r1_) / at(Ca, r0) - 1
    out[np.asarray(r1_) >= T] = np.nan
    return out


def mkt_cc(r0, r1_):
    out = at(MKT, r1_) / at(MKT, r0) - 1
    out[np.asarray(r1_) >= T] = np.nan
    return out


ev["Y_P"] = roc(i1 + 5, i1 + 24)
ev["Y_P5"] = roc(i1 + 5, i1 + 9)
ev["Y_P60"] = roc(i1 + 5, i1 + 64)
ev["Y_C"] = roc(i1, i1 + 24)
ev["Y_M"] = roc(i1, i1 + 4)
ev["Y_crowd"] = rcc(i1 + 24, i1 + 64)
ev["Y_pre"] = rcc(p - 10, p)
ev["Y_CY"] = rcc(i1 + 1, i1 + 19)
ev["Y_d0"] = rcc(i0 - 1, i0 + 24)                 # 公布前一日收盤 → 公布後約 25 個交易日（含公布當天）
# 市場調整（扣同窗口股票池等權報酬；開盤進場者以前一日收盤近似市場起點）
ev["Y_P_adj"] = rcc(i1 + 4, i1 + 24) - mkt_cc(i1 + 4, i1 + 24)   # 兩條腿都從 d5 收盤起算
# 截斷到下一次公布前一日
end_nx = np.minimum(i1 + 24, inx)
ynx = roc(i1 + 5, end_nx)
ynx[end_nx < i1 + 5] = np.nan
ynx[i1 + 24 >= T] = np.nan
ev["Y_Pnx"] = ynx
ev["next_in_P"] = inx < i1 + 24
# 漲跌停：d1–d6 任一天收盤漲跌幅達上限
lim = np.zeros(len(ev), bool)
for o in range(0, 6):
    r = i1 + o
    ok = r < T
    lim[ok] |= LIM[r[ok], j[ok]]
ev["limit_d1_d6"] = lim
ev["d1"] = cal_np[np.minimum(i1, T - 1)]
ev["vol_d1"] = at(V, i1)
ev["vol_d6"] = at(V, i1 + 5)

ev["mcap"] = at(MC, ime)
ev["mom"] = rcc(p - 251, p - 20)
ev["rev1m"] = rcc(p - 20, p)
ev["rev_L"] = rcc(p - 30, p - 10)                 # 設計 L 用：d−31 → d−11
ev["mcap_L"] = at(MC, p - 10)                      # 設計 L 用：d−11 市值（月底可能落在 d−10..d−1 之內）
ev["d_m10"] = cal_np[np.clip(p - 9, 0, T - 1)]     # d−10 的日期（上月驚喜要早於此日才算已知）


def zwin(L, k, H, end_idx, hist_end_idx, zero_rule="zero"):
    R, mu_, sd_ = WIN[(L, k, H)]
    s = at(R, end_idx)
    m = at(mu_, hist_end_idx)
    d = at(sd_, hist_end_idx)
    z = (s - m) / np.where(d > 0, d, np.nan)
    if zero_rule == "zero":
        z = np.where((d == 0) & np.isfinite(s) & np.isfinite(m), 0.0, z)
    return s, z, d


INST = ("F", "T", "D")
for H, tag in ((HIST, ""), (HIST_ALT, "_h30")):
    for k in INST:
        s, z, d = zwin(5, k, H, i1 + 4, i1 - 1)
        ev[f"S5_{k}{tag}"], ev[f"z5_{k}{tag}"] = s, z
        if tag == "":
            ev[f"sd5_{k}"] = d
            ev[f"z5nan_{k}"] = zwin(5, k, H, i1 + 4, i1 - 1, zero_rule="nan")[1]
            s, z, _ = zwin(10, k, H, p, p - 10)
            ev[f"S10pre_{k}"], ev[f"z10pre_{k}"] = s, z
            s, z, _ = zwin(20, k, H, i1 + 24, i1 - 1)          # 同期設計：d6–d25
            ev[f"S20_{k}"], ev[f"z20_{k}"] = s, z
            s, z, _ = zwin(5, k, H, i0 + 4, i0 - 1)            # 公布日當天起算 d0–d4
            ev[f"S5d0_{k}"], ev[f"z5d0_{k}"] = s, z
            ev[f"SH5_{k}"] = at(SHW[k], i1 + 4)                # 淨買超 ÷ 流通股數，d1–d5
# 窗口超出法人資料尾端 → 缺漏
ev.loc[i1 + 4 >= T, [c for c in ev.columns if c.startswith(("S5_", "z5_", "z5nan_", "SH5_"))]] = np.nan
ev.loc[i1 + 24 >= T, [c for c in ev.columns if c.startswith(("S20_", "z20_"))]] = np.nan


def combos(prefix_z, out, src_s=None):
    zs = ev[[f"{prefix_z}_{k}" for k in INST]]
    ev[f"Mmin_{out}"] = zs.min(axis=1, skipna=False)
    ev[f"Msum_{out}"] = zs.sum(axis=1, min_count=3)
    if src_s:
        ss = ev[[f"{src_s}_{k}" for k in INST]]
        ev[f"Sraw_{out}"] = ss.sum(axis=1, min_count=3)                    # 原始強度合計
        ev[f"Ncnt_{out}"] = (ss > 0).sum(axis=1).where(ss.notna().all(axis=1))   # 淨買超法人個數 0–3
        ev[f"Mbin_{out}"] = (ss > 0).all(axis=1).astype(float).where(ss.notna().all(axis=1))


combos("z5", "post", "S5")
zs = ev[[f"z5_{k}_h30" for k in INST]]
ev["Mmin_post_h30"] = zs.min(axis=1, skipna=False)
zs = ev[[f"z5nan_{k}" for k in INST]]
ev["Mmin_post_nan"] = zs.min(axis=1, skipna=False)                            # 從未交易 → 缺漏
ev["MminFT_post"] = ev[["z5_F", "z5_T"]].min(axis=1, skipna=False)
ev["eligible3"] = (ev[[f"sd5_{k}" for k in INST]] > 0).all(axis=1)           # 三個法人過去都有交易
ev["SHsum_post"] = ev[[f"SH5_{k}" for k in INST]].sum(axis=1, min_count=3)
ev["Mtier_post"] = (ev["Mbin_post"].fillna(0) + (ev["Mbin_post"].fillna(0) * (ev["Mmin_post"] > 1)) + (ev["Mbin_post"].fillna(0) * (ev["Mmin_post"] > 2))).where(ev["Mbin_post"].notna() & ev["Mmin_post"].notna())
combos("z10pre", "pre", "S10pre")
combos("z20", "con", "S20")
combos("z5d0", "d0", "S5d0")

# 淨值市價比（同 v1）
be = pd.read_csv(os.path.join(DATA, "book_equity_quarterly.csv"), dtype={"id": str})
be["avail_date"] = pd.to_datetime(be["avail_date"])
be = be[["id", "avail_date", "equity_parent"]].dropna().rename(columns={"id": "code"}).sort_values("avail_date")
ev = ev.sort_values("A")
ev["A_m1"] = ev["A"] - pd.Timedelta(days=1)
ev = pd.merge_asof(ev, be, left_on="A_m1", right_on="avail_date", by="code", direction="backward")
ev["bm"] = (ev["equity_parent"] / 1000.0) / ev["mcap"]
ev.loc[~(ev["equity_parent"] > 0) | ~(ev["mcap"] > 0), "bm"] = np.nan
ev.loc[(ev["A"] - ev["avail_date"]).dt.days > 200, "bm"] = np.nan
ev["bm_L"] = (ev["equity_parent"] / 1000.0) / ev["mcap_L"]
ev.loc[~(ev["equity_parent"] > 0) | ~(ev["mcap_L"] > 0) | ev["bm"].isna(), "bm_L"] = np.nan

dl = pd.read_csv(os.path.join(DATA, "delist_classification.csv"), dtype={"id": str})
dl["delist_dt"] = pd.to_datetime(dl["delist_date"].astype(str), format="%Y%m%d", errors="coerce")
ev = ev.merge(dl[["id", "delist_dt", "label"]].rename(columns={"id": "code", "label": "delist_label"}), on="code", how="left")
ev["d25"] = cal_np[np.minimum(ev["i1"].to_numpy() + 24, T - 1)]
ev["delist_in_P"] = ev["delist_dt"].notna() & (ev["delist_dt"] > ev["A"]) & (ev["delist_dt"] <= ev["d25"])
ev["ever_delisted"] = ev["delist_dt"].notna()

drop = ["ann", "yoy_w", "rev_ly", "ind_mr", "mend", "pxdate", "stale", "TSE 產業別", "in_univ", "ymp", "next_ann", "A_m1",
        "avail_date", "equity_parent", "ime", "j", "inx"]
ev = ev.drop(columns=[c for c in drop if c in ev.columns]).sort_values(["ym", "code"]).reset_index(drop=True)
ev.to_parquet(os.path.join(OUT, "events_v2.parquet"), index=False)
log("events_v2 saved", ev.shape)
log("X v1 vs v2 corr:", ev[["X_v1", "X"]].corr().iloc[0, 1].round(4), " X NaN share:", ev["X"].isna().mean().round(4))
log("eligible3 share:", ev["eligible3"].mean().round(3), " limit_d1_d6 share:", ev["limit_d1_d6"].mean().round(3),
    " next_in_P share:", ev["next_in_P"].mean().round(3))
log("bm missing among ever-delisted:", ev.loc[ev["ever_delisted"], "bm"].isna().mean().round(3),
    " others:", ev.loc[~ev["ever_delisted"], "bm"].isna().mean().round(3))
