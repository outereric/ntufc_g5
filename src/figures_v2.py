# -*- coding: utf-8 -*-
"""報告用圖（v2）：路徑圖、中介比例森林圖、Rank IC 逐年。只讀 out/ 的結果檔，不碰原始資料。"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Microsoft YaHei", "Noto Sans CJK TC", "Noto Sans CJK JP", "SimHei", "Heiti TC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
main = pd.read_csv(os.path.join(OUT, "v2_main.csv"))
des = pd.read_csv(os.path.join(OUT, "v2_designs.csv"))
mdef = pd.read_csv(os.path.join(OUT, "v2_M_definitions.csv"))
lchk = pd.read_csv(os.path.join(OUT, "v2c_L_more.csv"))


def get(df, key, col="spec"):
    return df[df[col] == key].iloc[0]


# ---------------------------------------------------------------- 圖 2：路徑圖（兩個設計並排）
def path(ax, r, title, mname, yname):
    ax.set_xlim(0, 10); ax.set_ylim(0, 7); ax.axis("off")
    box = dict(boxstyle="round,pad=0.5", fc="#f3f4f6", ec="#374151")
    ax.text(1.2, 1.2, "X\n營收驚喜", ha="center", va="center", fontsize=12, bbox=box)
    ax.text(5, 5.6, f"M\n{mname}", ha="center", va="center", fontsize=12, bbox=box)
    ax.text(8.8, 1.2, f"Y\n{yname}", ha="center", va="center", fontsize=12, bbox=box)
    kw = dict(arrowstyle="-|>", lw=1.6, color="#374151")
    ax.annotate("", xy=(4.1, 5.0), xytext=(1.8, 1.9), arrowprops=kw)
    ax.annotate("", xy=(8.2, 1.9), xytext=(5.9, 5.0), arrowprops=kw)
    ax.annotate("", xy=(7.6, 1.2), xytext=(2.4, 1.2), arrowprops=kw)
    ax.text(2.2, 3.7, f"a = {r['a']:.3f}\n(t = {r['a_t']:.1f})", fontsize=10, ha="center")
    ax.text(7.9, 3.7, f"b = {r['b']:.3f}\n(t = {r['b_t']:.1f})", fontsize=10, ha="center")
    ax.text(5, 0.25, f"總效果 c = {r['c']:.3f} (t {r['c_t']:.1f})　直接 c′ = {r['c'] - r['ind']:.3f}\n"
                     f"間接 a×b = {r['ind']:.4f} (t {r['ind_t']:.1f})，佔總效果 {100 * r['prop']:.2f}%"
                     f"［95% CI {100 * r['prop_lo']:.1f}%, {100 * r['prop_hi']:.1f}%］", fontsize=10, ha="center")
    ax.set_title(title, fontsize=12)


fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
path(axes[0], get(main, "P_main_IS"), "主要設計 P（樣本內 2013–2020）：公布後 d1–d5 同步買超 → d6–d25 報酬",
     "公布後 5 日同步買超\n（D1 定義：三法人 z 取最小）", "d6–d25 報酬（%）")
r = lchk[(lchk.spec == "L_raw_Xlag") & (lchk.period == "IS")].iloc[0]
path(axes[1], r, "公布前設計 L（樣本內，控制上月驚喜）：公布前 10 日法人買超與公布前股價",
     "公布前 10 日法人買超\n（原始強度，排名）", "公布前 10 日報酬（%）")
fig.text(0.5, 0.005, "係數單位：X、M 為每月橫斷面標準化（1 個標準差）；Y 為報酬 %。右圖 M、Y 同期，屬描述性關聯，不代表因果。",
         ha="center", fontsize=9, color="#555")
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(os.path.join(OUT, "fig_paths.png"), dpi=140)

# ---------------------------------------------------------------- 圖 3：中介比例森林圖
items = []
def add(label, df, key, col="spec", period=None):
    d = df[df[col] == key]
    if "date_fe" in d.columns:
        d = d[d["date_fe"] == False]
    if period is not None:
        d = d[d["period"] == period]
    if len(d):
        x = d.iloc[0]
        items.append((f"{label}（c={x['c']:.2f}）", x["prop"], x["prop_lo"], x["prop_hi"]))

add("P 主要（D1 定義 min-z）｜樣本內", main, "P_main_IS")
add("P 主要（D1 定義 min-z）｜樣本外", main, "P_main_OOS")
for M_, lab in (("Sraw_post", "P 原始強度"), ("Ncnt_post", "P 淨買法人個數"), ("Mbin_post", "P 三者皆淨買（0/1）")):
    for pn, pl in (("IS", "樣本內"), ("OOS", "樣本外")):
        d = mdef[(mdef["M"] == M_) & (mdef["period"] == pn) & (mdef["filter"].fillna("") == "") & (mdef["date_fe"] == False)]
        if len(d):
            x = d.iloc[0]; items.append((f"{lab}｜{pl}（c={x['c']:.2f}）", x["prop"], x["prop_lo"], x["prop_hi"]))
for key, lab in (("C_mech_raw", "C 同期 d1–d25（原始強度）"), ("CON_raw", "同期 d6–d25（原始強度）"),
                 ("D0_raw", "公布當天起算（原始強度）")):
    for pn, pl in (("IS", "樣本內"), ("OOS", "樣本外")):
        add(f"{lab}｜{pl}", des, f"{key}_{pn}")
for key, lab in (("L_raw_base", "L 公布前買超與公布前漲幅"), ("L_raw_Xlag", "L 同上，控制上月驚喜"),
                 ("L_ordered_early2late", "L 前 5 日買超 → 後 5 日漲幅")):
    for pn, pl in (("IS", "樣本內"), ("OOS", "樣本外")):
        add(f"{lab}｜{pl}", lchk, key, period=pn)
items = items[::-1]
fig, ax = plt.subplots(figsize=(10, 0.42 * len(items) + 1.4))
ys = np.arange(len(items))
for yv, (lab, p, lo, hi) in zip(ys, items):
    col = "#2563eb" if lab.startswith("L ") else ("#dc2626" if ("同期" in lab or "當天" in lab) else "#111827")
    ax.errorbar(100 * p, yv, xerr=[[100 * (p - lo)], [100 * (hi - p)]], fmt="o", color=col, capsize=3)
ax.set_yticks(ys); ax.set_yticklabels([i[0] for i in items], fontsize=9)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("間接效果占總效果的比例（%），95% 區塊拔靴信賴區間")
ax.set_title("營收驚喜的效果中，與法人買超「共同變動」的比例（黑：預測型，時間順序乾淨；紅：同期；藍：公布前）\n各列的報酬窗口不同（括號內為該列總效果 c），比例不能跨列直接比較；紅、藍兩類不代表因果", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_forest.png"), dpi=140)

# ---------------------------------------------------------------- 圖 4：Rank IC 逐年（X 對 Y_P）
ev = pd.read_parquet(os.path.join(OUT, "events_v2.parquet"), columns=["ym", "X", "Y_P", "Y_Pnx"])
ic = ev.dropna(subset=["X", "Y_P"]).groupby("ym").apply(lambda g: stats.spearmanr(g["X"], g["Y_P"]).statistic if len(g) > 100 else np.nan)
icn = ev.dropna(subset=["X", "Y_Pnx"]).groupby("ym").apply(lambda g: stats.spearmanr(g["X"], g["Y_Pnx"]).statistic if len(g) > 100 else np.nan)
yr = pd.DataFrame({"d6–d25": ic, "截斷到下次公布前": icn}).dropna(how="all")
yr.index = yr.index.str[:4]
ym = yr.groupby(level=0).mean()
fig, ax = plt.subplots(figsize=(10, 4))
ym.plot.bar(ax=ax, color=["#111827", "#9ca3af"])
ax.axhline(0, color="black", lw=0.6)
ax.axvline(7.5, color="#dc2626", ls="--", lw=1)
ax.text(7.6, ax.get_ylim()[1] * 0.9, "← 樣本內｜樣本外 →", color="#dc2626", fontsize=9)
ax.set_ylabel("平均月 Rank IC"); ax.set_xlabel("營收月份所屬年度")
ax.set_title("營收驚喜的 Rank IC 逐年（每月橫斷面 Spearman 相關的年平均）")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_ic_yearly.png"), dpi=140)
ym.to_csv(os.path.join(OUT, "v2_ic_yearly.csv"), encoding="utf-8-sig")
print(ym.round(3))
print("saved")
