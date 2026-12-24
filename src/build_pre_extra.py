# -*- coding: utf-8 -*-
"""公布前設計 L 的補充變數（二輪紅隊後，事後新增）。讀 out/events_v2.parquet，補上：
- 公布前分段窗口的原始買超強度（各法人與合計）：d−10..d−6、d−5..d−1、d−5..d−1（5 日窗）、d−20..d−1（20 日窗）
- 分段報酬：Y_pre_early = d−11 收盤 → d−6 收盤；Y_pre_late = d−6 收盤 → d−1 收盤；Y_pre20 = d−21 → d−1
- 三法人公布前 120 日是否都有交易（pre_active3）
- 截斷報酬的實際窗口長度（len_nx，交易日數）
輸出 out/events_pre_extra.parquet（以 code, ym 合併）。
"""
import os

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

DATA = os.environ.get("NTUFC5_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ntufc5_data"))   # 用環境變數 NTUFC5_DATA 指定資料夾
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
CODE_RE = r"[1-9]\d{3}"

px = ds.dataset(os.path.join(DATA, "adj_price.parquet")).to_table(
    columns=["公司簡稱", "年月日", "收盤價(元)", "成交量(千股)", "市場別"],
    filter=ds.field("年月日") >= "20110101").to_pandas()
px = px[px["公司簡稱"].str.fullmatch(CODE_RE) & px["市場別"].isin(["TSE", "OTC"])]
px["date"] = pd.to_datetime(px["年月日"], format="%Y%m%d")
px = px.drop_duplicates(["date", "公司簡稱"], keep="last")
cal = pd.DatetimeIndex(np.sort(px["date"].unique()))
codes = np.sort(px["公司簡稱"].unique())
T = len(cal)
C = px.pivot(index="date", columns="公司簡稱", values="收盤價(元)").reindex(index=cal, columns=codes).astype("float32")
V = px.pivot(index="date", columns="公司簡稱", values="成交量(千股)").reindex(index=cal, columns=codes).astype("float32")
del px
C = C.where(C > 0)
traded = C.notna()
Cf = C.ffill().to_numpy()
ADV = V.rolling(20, min_periods=10).mean().shift(1)
ADV = ADV.where(ADV > 0)

ii = ds.dataset(os.path.join(DATA, "insti_invest.parquet")).to_table(
    columns=["公司簡稱", "年月日", "外資買賣超(張)", "投信買賣超(張)", "自營買賣超(張)"],
    filter=ds.field("年月日") >= "20110101").to_pandas()
ii = ii[ii["公司簡稱"].isin(set(codes))]
ii["date"] = pd.to_datetime(ii["年月日"], format="%Y%m%d")
ii = ii.drop_duplicates(["date", "公司簡稱"], keep="last")
CS, ACT = {}, {}
for k, col in (("F", "外資買賣超(張)"), ("T", "投信買賣超(張)"), ("D", "自營買賣超(張)")):
    w = ii.pivot(index="date", columns="公司簡稱", values=col).reindex(index=cal, columns=codes)
    w = w.where(traded, 0).fillna(0)
    s = (w / ADV).astype("float64")
    CS[k] = s.fillna(0).cumsum().to_numpy() + 0.0          # 累積和：窗口加總 = CS[end] − CS[start−1]
    NAN = s.isna().to_numpy()
    CS[k + "_nan"] = np.cumsum(NAN, axis=0)               # 窗口內缺漏天數
    ACT[k] = (w != 0).rolling(120, min_periods=1).sum().to_numpy()   # 過去 120 日有交易的天數
del ii

ev = pd.read_parquet(os.path.join(OUT, "events_v2.parquet"), columns=["code", "ym", "A", "i1", "i0", "p", "A_next"])
col_ix = {c: j for j, c in enumerate(codes)}
ev["j"] = ev["code"].map(col_ix)
ev = ev[ev["j"].notna()].copy()
j = ev["j"].astype(int).to_numpy()
p = ev["p"].to_numpy()
i1 = ev["i1"].to_numpy()


def at(a, rows):
    rows = np.asarray(rows)
    ok = (rows >= 0) & (rows < T)
    out = np.full(len(rows), np.nan)
    out[ok] = a[rows[ok], j[ok]]
    return out


def wsum(k, start, end):
    """窗口 [start, end]（含）的買超強度加總；窗口內任一天缺漏 → NaN。"""
    s = at(CS[k], end) - np.where(start - 1 >= 0, at(CS[k], start - 1), 0.0)
    n = at(CS[k + "_nan"], end) - np.where(start - 1 >= 0, at(CS[k + "_nan"], start - 1), 0.0)
    s[n > 0] = np.nan
    s[(start < 0)] = np.nan
    return s


for tag, (st, en) in {"e": (p - 9, p - 5), "l": (p - 4, p), "w20": (p - 19, p)}.items():
    parts = [wsum(k, st, en) for k in ("F", "T", "D")]
    for k, v in zip(("F", "T", "D"), parts):
        ev[f"Spre_{tag}_{k}"] = v
    ev[f"Spre_{tag}"] = np.sum(parts, axis=0)
ev["Spre_w5"] = ev["Spre_l"]                                   # d−5..d−1
ev["Y_pre_early"] = at(Cf, p - 5) / at(Cf, p - 10) - 1
ev["Y_pre_late"] = at(Cf, p) / at(Cf, p - 5) - 1
ev["Y_pre20"] = at(Cf, p) / at(Cf, p - 20) - 1
ev["Y_pre5"] = ev["Y_pre_late"]
ev["rev_L20"] = at(Cf, p - 20) / at(Cf, p - 40) - 1             # 20 日窗用的控制：d−41 → d−21
ev["pre_active3"] = np.all([at(ACT[k], p - 10) > 0 for k in ("F", "T", "D")], axis=0)
# 截斷報酬窗口長度
nA = ev["A_next"].to_numpy()
cal_np = cal.to_numpy()
inx = np.where(pd.isna(nA), 10 ** 9, np.searchsorted(cal_np, np.where(pd.isna(nA), cal_np[-1], nA), side="left") - 1)
end_nx = np.minimum(i1 + 24, inx)
ev["len_nx"] = np.where((end_nx >= i1 + 5) & (i1 + 24 < T), end_nx - (i1 + 5) + 1, np.nan)
keep = ["code", "ym"] + [c for c in ev.columns if c.startswith(("Spre_", "Y_pre_", "Y_pre20", "Y_pre5", "rev_L20"))] + ["pre_active3", "len_nx"]
ev[keep].to_parquet(os.path.join(OUT, "events_pre_extra.parquet"), index=False)
print("saved", ev[keep].shape)
print(ev[["Spre_e", "Spre_l", "Spre_w20", "Y_pre_early", "Y_pre_late", "len_nx"]].describe().T.round(3))
print("pre_active3 share", ev["pre_active3"].mean().round(3))
