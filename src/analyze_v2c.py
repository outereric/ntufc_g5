# -*- coding: utf-8 -*-
"""二輪紅隊後的補充檢驗（事後新增，全部探索性）。輸出 out/v2c_L_more.csv、out/v2c_misc.csv。
A. 公布前設計 L 的替代解釋：公布日期固定效果、排除季報月、控制同期股價後的 a、時間分段（前 5 日買超 → 後 5 日股價）、
   5／20 日窗口、其他 M 定義、依法人是否有交易分組。
B. 設計 P：原始強度改用縮尾標準化（盲重算員發現排名轉換會影響 b）。
C. 截斷報酬的每日漂移率。
"""
import os
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

if __package__:
    from . import medlib
else:
    import medlib


def run_supplementary(out_dir):
    """Run the additional pre-announcement and timing checks."""
    ev = pd.read_parquet(os.path.join(out_dir, "events_v2.parquet"))
    ev = ev.merge(pd.read_parquet(os.path.join(out_dir, "events_pre_extra.parquet")), on=["code", "ym"], how="left")
    ev["logmc"] = np.log(ev["mcap"].where(ev["mcap"] > 0))
    ev["logmc_L"] = np.log(ev["mcap_L"].where(ev["mcap_L"] > 0))
    for c in [c for c in ev.columns if c.startswith("Y_")]:
        ev[c] = ev[c] * 100.0
    ev["qmonth"] = ev["ym"].str[4:].isin(["03", "04", "05", "08", "11"])
    ev = ev.sort_values(["code", "ym"])
    ev["ymp"] = pd.PeriodIndex(pd.to_datetime(ev["ym"] + "01"), freq="M")
    prev = ev.groupby("code")[["ymp", "X", "A"]].shift(1)
    # 上月驚喜：上月公布日要嚴格早於本月 d−10 的日期（二輪程式審查：原「早 14 天」規則有 65 筆漏網）
    ev["X_lag"] = prev["X"].where((prev["ymp"] == ev["ymp"] - 1) & (prev["A"] < ev["d_m10"]))
    base = ev.dropna(subset=["X_lag"])
    CL0 = ["logmc_L", "bm_L", "mom", "rev_L"]          # d−11 的市值與淨值市價比；d−31→d−11 反轉
    CL = CL0 + ["X_lag"]
    PER = {"IS": medlib.IS, "OOS": medlib.OOS}
    rows = []
    rng = np.random.default_rng(medlib.MEDIATION_SEED)

    def rec(name, df, m, y, controls, period, mx="rank", **kw):
        mon = medlib.monthly_mediation(medlib.sub(df, PER[period]), "X", m, y, controls, mx=mx, **kw)
        s = medlib.summarize(mon, rng=rng)
        rows.append(dict(spec=name, period=period, months=s["months"], avg_n=round(s["avg_n"]), c=s["c"]["mean"],
                         c_t=s["c"]["t"], a=s["a"]["mean"], a_t=s["a"]["t"], b=s["b"]["mean"], b_t=s["b"]["t"],
                         ind=s["ind"]["mean"], ind_t=s["ind"]["t"], prop=s["prop_mediated"],
                         prop_lo=s["boot"]["prop_ci"][0], prop_hi=s["boot"]["prop_ci"][1]))

    for pn in ("IS", "OOS"):
        rec("L_raw_base", base, "Sraw_pre", "Y_pre", CL0, pn)          # 同一樣本、不控制上月驚喜
        rec("L_min_base", base, "Mmin_pre", "Y_pre", CL0, pn, mx="wz")
        rec("L_raw_Xlag", base, "Sraw_pre", "Y_pre", CL, pn)
        rec("L_raw_Xlag_dateFE", base, "Sraw_pre", "Y_pre", CL, pn, date_fe=True)
        rec("L_raw_Xlag_noQmonth", base[~base["qmonth"]], "Sraw_pre", "Y_pre", CL, pn)
        # 控制同期股價（d−10..d−1）後，法人買超與驚喜還有沒有關聯：只看 a
        rec("L_raw_Xlag_ctrlYpre(a only)", base, "Sraw_pre", "Y_C", CL + ["Y_pre"], pn)
        # 時間分段：X → 前段買超（d−10..d−6）→ 後段股價（d−5..d−1），控制前段股價
        rec("L_ordered_early2late", base, "Spre_e", "Y_pre_late", CL + ["Y_pre_early"], pn)
        rec("L_ordered_early2late_dateFE", base, "Spre_e", "Y_pre_late", CL + ["Y_pre_early"], pn, date_fe=True)
        rec("L_raw_Xlag_ctrlYpre_dateFE(a only)", base, "Sraw_pre", "Y_C", CL + ["Y_pre"], pn, date_fe=True)
        # 窗口長度
        rec("L_w5", base, "Spre_w5", "Y_pre5", CL, pn)
        rec("L_w20", base, "Spre_w20", "Y_pre20", ["logmc_L", "bm_L", "mom", "rev_L20", "X_lag"], pn)
        # 其他 M 定義
        for mv, tf in (("Mmin_pre", "wz"), ("Msum_pre", "wz"), ("Ncnt_pre", "wz"), ("Mbin_pre", "wz"),
                       ("S10pre_F", "rank"), ("S10pre_T", "rank"), ("S10pre_D", "rank"),
                       ("z10pre_F", "wz"), ("z10pre_T", "wz"), ("z10pre_D", "wz"), ("Sraw_pre", "wz")):
            rec(f"L_M={mv}({tf})", base, mv, "Y_pre", CL, pn, mx=tf)
        # 依公布前 120 日三法人是否都有交易
        rec("L_raw_Xlag_active3", base[base["pre_active3"] == True], "Sraw_pre", "Y_pre", CL, pn)
        rec("L_raw_Xlag_notactive3", base[base["pre_active3"] == False], "Sraw_pre", "Y_pre", CL, pn)
        # B. 設計 P：原始強度用縮尾標準化
        rec("P_Sraw_winsorz", ev, "Sraw_post", "Y_P", medlib.CONTROLS, pn, mx="wz")
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(out_dir, "v2c_L_more.csv"), index=False, encoding="utf-8-sig")

    # C. 每日漂移率
    misc = []
    for pn in ("IS", "OOS"):
        d = medlib.sub(ev, PER[pn])
        misc.append(dict(period=pn, mean_len_trunc=float(d["len_nx"].mean()), share_trunc=float(d["next_in_P"].mean())))
    drift = pd.DataFrame(misc)
    drift.to_csv(os.path.join(out_dir, "v2c_misc.csv"), index=False, encoding="utf-8-sig")
    return out, drift


def main():
    warnings.filterwarnings("ignore")
    out, drift = run_supplementary(Path(__file__).resolve().parent / "out")
    with pd.option_context("display.width", 250):
        print(out.round(4).to_string(index=False))
        print(drift.round(3))


if __name__ == "__main__":
    main()
