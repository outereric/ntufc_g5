# -*- coding: utf-8 -*-
"""事件時間圖 v2：以公布日（d0 = 公布當天或之後第一個交易日）為中心，d−20 … d+40，依營收驚喜五分位。
上排：平均；下排：中位數（每個事件先累積，再取跨事件中位數）。
累積超額報酬 = 個股日報酬 − 股票池（非金融）等權日報酬。法人買超強度 = 淨買超 ÷ d0 前 20 日平均成交量。
樣本：樣本內 2013–2020。輸出 out/fig_event_v2.png、out/v2_event_profiles.csv。
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.dataset as ds

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Microsoft YaHei", "Noto Sans CJK TC", "Noto Sans CJK JP", "SimHei", "Heiti TC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
DATA = os.environ.get("NTUFC5_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ntufc5_data"))   # 用環境變數 NTUFC5_DATA 指定資料夾
PRE, POST = 20, 40

ev = pd.read_parquet(os.path.join(OUT, "events_v2.parquet"), columns=["code", "ym", "i0", "X"])
ev = ev[(ev["ym"] >= "201301") & (ev["ym"] <= "202012") & ev["X"].notna()].copy()
ev["q"] = ev.groupby("ym")["X"].transform(lambda s: np.ceil(s.rank(pct=True) * 5).clip(1, 5)).astype(int)

px = ds.dataset(os.path.join(DATA, "adj_price.parquet")).to_table(
    columns=["公司簡稱", "年月日", "收盤價(元)", "成交量(千股)", "市場別", "TSE 產業別"],
    filter=ds.field("年月日") >= "20110101").to_pandas()
px = px[px["公司簡稱"].str.fullmatch(r"[1-9]\d{3}") & px["市場別"].isin(["TSE", "OTC"])]
px["date"] = pd.to_datetime(px["年月日"], format="%Y%m%d")
px = px.drop_duplicates(["date", "公司簡稱"], keep="last")
cal = pd.DatetimeIndex(np.sort(px["date"].unique()))
codes = np.sort(px["公司簡稱"].unique())
fin = set(px.loc[px["TSE 產業別"].isin({"17", "91"}), "公司簡稱"])
C = px.pivot(index="date", columns="公司簡稱", values="收盤價(元)").reindex(index=cal, columns=codes).astype("float32")
V = px.pivot(index="date", columns="公司簡稱", values="成交量(千股)").reindex(index=cal, columns=codes).astype("float32")
del px
C = C.where(C > 0)
Rt = C / C.ffill().shift(1) - 1
Rt = Rt.where(Rt.abs() < 0.5)
mkt = Rt.loc[:, [c not in fin for c in codes]].mean(axis=1)
AR = Rt.sub(mkt, axis=0).fillna(0).to_numpy(np.float32)
ADV = V.rolling(20, min_periods=10).mean().shift(1).to_numpy(np.float32)
del Rt, V

ii = ds.dataset(os.path.join(DATA, "insti_invest.parquet")).to_table(
    columns=["公司簡稱", "年月日", "外資買賣超(張)", "投信買賣超(張)", "自營買賣超(張)"],
    filter=ds.field("年月日") >= "20110101").to_pandas()
ii = ii[ii["公司簡稱"].isin(set(codes))]
ii["date"] = pd.to_datetime(ii["年月日"], format="%Y%m%d")
ii = ii.drop_duplicates(["date", "公司簡稱"], keep="last")
NET = {}
for k, col in (("外資", "外資買賣超(張)"), ("投信", "投信買賣超(張)"), ("自營商", "自營買賣超(張)")):
    NET[k] = ii.pivot(index="date", columns="公司簡稱", values=col).reindex(index=cal, columns=codes).fillna(0).to_numpy(np.float32)
del ii

col_ix = {c: j for j, c in enumerate(codes)}
ev["j"] = ev["code"].map(col_ix)
ev = ev[ev["j"].notna()]
j = ev["j"].astype(int).to_numpy()
i0 = ev["i0"].to_numpy()
T = len(cal)
offs = np.arange(-PRE, POST + 1)
rr = i0[:, None] + offs[None, :]
valid = (rr >= 0) & (rr < T)
rows = np.clip(rr, 0, T - 1)
adv0 = ADV[np.clip(i0 - PRE, 0, T - 1), j]          # 以 d−20 前 20 日均量標準化（不受事件期影響）
adv0 = np.where(adv0 > 0, adv0, np.nan)
q = ev["q"].to_numpy()

series = {"報酬": np.where(valid, AR[rows, j[:, None]], np.nan) * 100}
for k in NET:
    series[k] = np.where(valid, NET[k][rows, j[:, None]], np.nan) / adv0[:, None] * 100

out = {"offset": offs}
fig, axes = plt.subplots(2, 4, figsize=(21, 9), sharex=True)
titles = {"報酬": "累積超額報酬（%）", "外資": "外資累積買超（佔均量 %）", "投信": "投信累積買超（佔均量 %）",
          "自營商": "自營商累積買超（佔均量 %）"}
for ci, (k, arr) in enumerate(series.items()):
    cum = np.nancumsum(arr, axis=1)
    cum[~np.isfinite(arr).any(axis=1)] = np.nan
    for qq in range(1, 6):
        m = q == qq
        mean = np.nanmean(arr[m], axis=0).cumsum()
        med = np.nanmedian(cum[m], axis=0)
        out[f"{k}_mean_Q{qq}"] = mean
        out[f"{k}_median_Q{qq}"] = med
        lw = 2.2 if qq in (1, 5) else 1
        axes[0, ci].plot(offs, mean, lw=lw, label=f"Q{qq}")
        axes[1, ci].plot(offs, med, lw=lw, label=f"Q{qq}")
    axes[0, ci].set_title(titles[k] + "｜平均")
    axes[1, ci].set_title(titles[k] + "｜中位數")
for ax in axes.ravel():
    ax.axvline(0, color="gray", ls="--", lw=0.8)
    for v in (1, 5, 6, 25):
        ax.axvline(v, color="gray", ls=":", lw=0.6)
    ax.axhline(0, color="black", lw=0.5)
for ax in axes[1]:
    ax.set_xlabel("相對公布日的交易日（0 = 公布當天）")
axes[0, 0].legend(title="營收驚喜五分位", fontsize=8)
fig.suptitle("營收公布前後的價格與三大法人買賣（樣本內 2013–2020，依營收驚喜五分位）；虛線＝公布日，點線＝d1、d5、d6、d25", fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_event_v2.png"), dpi=130)
pd.DataFrame(out).to_csv(os.path.join(OUT, "v2_event_profiles.csv"), index=False, encoding="utf-8-sig")
print("saved", len(ev))
