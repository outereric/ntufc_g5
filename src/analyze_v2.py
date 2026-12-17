# -*- coding: utf-8 -*-
"""中介效果統計 v2（第一輪紅隊後）。輸入 out/events_v2.parquet；輸出 out/v2_*.csv、out/v2_results.json。

主要檢定 P1–P5 的定義與 v1 相同（ANALYSIS_PLAN.md 第 5 節）；X 改用 v2（公布日遮罩，見變更紀錄）。
其餘全部是事後新增的穩健性與探索性分析，報告時一律標明。
"""
import json
import os
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

if __package__:
    from . import medlib
else:
    import medlib


PER = {"IS": medlib.IS, "OOS": medlib.OOS, "FULL": medlib.FULL}
SIZE = {0: "small", 1: "mid", 2: "large"}


def pooled_twoway(df, x="X", m="Mmin_post", y="Y_P", controls=medlib.CONTROLS):
    d = medlib.sub(df, medlib.IS)[[x, m, y, "ym", "code", "ind"] + controls].dropna().copy()
    for c in [x, m] + controls:
        d[c] = d.groupby("ym")[c].transform(medlib.winsor_z)
    d = d.dropna()
    base = pd.concat([d[controls], pd.get_dummies(d["ym"], drop_first=True, dtype=float),
                      pd.get_dummies(d["ind"], drop_first=True, dtype=float)], axis=1)
    groups = np.column_stack([pd.factorize(d["code"])[0], pd.factorize(d["ym"])[0]])
    out = {}
    for nm, yy, xs in (("c", d[y], [x]), ("a", d[m], [x]), ("b_cp", d[y], [x, m])):
        Xm = sm.add_constant(pd.concat([d[xs], base], axis=1))
        r = sm.OLS(yy.values, Xm.values).fit(cov_type="cluster", cov_kwds={"groups": groups})
        names = ["const"] + list(Xm.columns[1:])
        out[nm] = {v: dict(coef=float(r.params[names.index(v)]), t=float(r.tvalues[names.index(v)])) for v in xs}
    out["n"] = int(len(d))
    return out


def double_sort(df, m, rng, nq_m=3, y="Y_P"):
    d = medlib.sub(df, medlib.IS).dropna(subset=["X", m, y]).copy()
    d["qx"] = np.ceil(d.groupby("ym")["X"].rank(pct=True) * 5).clip(1, 5).astype(int)
    if d[m].nunique() <= 4:
        d["qm"] = d[m].astype(int)
    else:
        d["_mj"] = d[m] + rng.uniform(-1e-9, 1e-9, len(d)) * (d[m].abs().max() + 1)   # 同值（大量 0）隨機拆開
        d["qm"] = np.ceil(d.groupby("ym")["_mj"].rank(pct=True) * nq_m).clip(1, nq_m).astype(int)
    cell = d.groupby(["ym", "qx", "qm"])[y].mean().unstack(["qx", "qm"])
    mean = cell.mean().unstack("qm")
    tstat = cell.apply(lambda s: medlib.nw(s)["t"]).unstack("qm")
    n = d.groupby(["qx", "qm"]).size().unstack("qm") / d["ym"].nunique()
    return mean, tstat, n


def rank_ic(df, f, y):
    r = {}
    for ym, g in df.groupby("ym"):
        d = g[[f, y]].dropna()
        if len(d) >= 100:
            r[ym] = stats.spearmanr(d[f], d[y]).statistic
    return pd.Series(r)


def quint(df, f, y, rng):
    r = []
    for ym, g in df.groupby("ym"):
        d = g[[f, y]].dropna()
        if len(d) < 100:
            continue
        tb = d[f] + rng.uniform(-1e-9, 1e-9, len(d)) * (d[f].abs().max() + 1)   # 同值隨機拆開（M 有大量 0）
        q = np.ceil(tb.rank(pct=True) * 5).clip(1, 5)
        mq = d.groupby(q)[y].mean()
        r.append(dict(ym=ym, all=d[y].mean(), **{f"Q{int(k)}": v for k, v in mq.items()}))
    t = pd.DataFrame(r).set_index("ym")
    t["Q5_Q1"] = t["Q5"] - t["Q1"]
    t["Q5_all"] = t["Q5"] - t["all"]
    return t


def perm_placebo(df, x="X", m="Mmin_post", y="Y_P", n_perm=500, seed=11):
    rng = np.random.default_rng(seed)
    pre = []
    for ym, g in df.groupby("ym"):
        r = medlib.month_design(g, x, m, y, medlib.CONTROLS)
        if r is None:
            continue
        yy, xx, mm, W, _ = r
        Qw, _ = np.linalg.qr(W)
        xr = xx - Qw @ (Qw.T @ xx)                      # x 對控制變數的殘差
        Qxw, _ = np.linalg.qr(np.column_stack([xx, W]))
        yr = yy - Qxw @ (Qxw.T @ yy)                    # y 對 [x, W] 的殘差
        pre.append((xr, Qxw, yr, mm))
    # 二輪程式審查：舊版同時打亂 a 與 b，虛無分配太窄（名目 5% 實際拒絕 12–20%）。
    # 改為 b 虛無：每月 a 用實際值，只打亂 M 對 [X, 控制] 的殘差，再投影掉 [X, 控制]。
    obs, A_, MR = [], [], []
    for xr, Qxw, yr, mm in pre:
        a = xr @ mm / (xr @ xr)
        mr_ = mm - Qxw @ (Qxw.T @ mm)
        obs.append(a * (mr_ @ yr) / (mr_ @ mr_))
        A_.append(a)
        MR.append(mr_)
    obs = float(np.mean(obs))
    dist = np.empty(n_perm)
    for b in range(n_perm):
        vals = []
        for (xr, Qxw, yr, mm), a, mr_ in zip(pre, A_, MR):
            mp = rng.permutation(mr_)
            mp = mp - Qxw @ (Qxw.T @ mp)
            vals.append(a * (mp @ yr) / (mp @ mp))
        dist[b] = np.mean(vals)
    return dict(observed=obs, perm_mean=float(dist.mean()), perm_sd=float(dist.std()),
                p=float((np.abs(dist) >= abs(obs)).mean()), n_perm=n_perm, months=len(pre))


class MediationAnalysis:
    """Run the mediation stages in order with one sample and bootstrap stream."""

    def __init__(self, out_dir):
        self.out_dir = Path(out_dir)
        ev = pd.read_parquet(os.path.join(self.out_dir, "events_v2.parquet"))
        ev["logmc"] = np.log(ev["mcap"].where(ev["mcap"] > 0))
        ev["logmc_L"] = np.log(ev["mcap_L"].where(ev["mcap_L"] > 0))
        for c in [c for c in ev.columns if c.startswith("Y_")]:
            ev[c] = ev[c] * 100.0
        ev["X_ind"] = ev["X"] - ev.groupby(["ym", "ind"])["X"].transform("mean")
        ev["trust_active"] = ev["sd5_T"] > 0
        ev["qmonth"] = ev["ym"].str[4:].isin(["03", "04", "05", "08", "11"])
        ev["Mmin_clip"] = ev[["z5_F", "z5_T", "z5_D"]].clip(-3, 3).min(axis=1, skipna=False)   # z 截在 ±3 再取最小
        self.events = ev
        self.results = {}
        self.monthly = {}
        # A fresh analysis uses the same stream as a new CLI process.
        self.rng = np.random.default_rng(medlib.MEDIATION_SEED)

    def _fit(self, name, df=None, x="X", m="Mmin_post", y="Y_P", controls=medlib.CONTROLS,
             period="IS", lag=medlib.NW_LAG, **kw):
        df = self.events if df is None else df
        mon = medlib.monthly_mediation(medlib.sub(df, PER[period]), x, m, y, controls, **kw)
        s = medlib.summarize(mon, lag, rng=self.rng)
        self.results[name] = s
        self.monthly[name] = mon
        return s

    def _row(self, name):
        s = self.results[name]
        r = {"spec": name, "months": s["months"], "avg_n": round(s["avg_n"], 0)}
        for k in ("c", "a", "b", "cp", "ind"):
            r[k], r[f"{k}_t"], r[f"{k}_p"] = s[k]["mean"], s[k]["t"], s[k]["p"]
        r["prop"] = s["prop_mediated"]
        if "boot" in s:
            r["ind_lo"], r["ind_hi"] = s["boot"]["ind_ci"]
            r["prop_lo"], r["prop_hi"] = s["boot"]["prop_ci"]
            r["boot_p"] = s["boot"]["ind_p"]
        return r

    def fit_primary(self):
        ev = self.events
        print("A. primary", flush=True)
        for pn in ("IS", "OOS", "FULL"):
            self._fit(f"P_main_{pn}", period=pn)
        need = ["X", "Mmin_post", "Y_P", "ind"] + medlib.CONTROLS
        evs = ev.dropna(subset=need).copy()
        evs["size_grp"] = (np.ceil(evs.groupby("ym")["mcap"].rank(method="first", pct=True) * 3) - 1).clip(0, 2)
        for g, lab in SIZE.items():
            for pn in ("IS", "OOS", "FULL"):
                self._fit(f"P_size_{lab}_{pn}", df=evs[evs["size_grp"] == g], period=pn)
        P5 = {}
        for pn in ("IS", "OOS", "FULL"):
            L = self.monthly[f"P_size_large_{pn}"].set_index("ym")
            S = self.monthly[f"P_size_small_{pn}"].set_index("ym")
            P5[pn] = {k: medlib.nw(L[k] - S[k]) for k in ("ind", "a", "b", "c")}
        # 公布時點固定效果版（程式審查第 1 點）：主要規格與 P5
        for pn in ("IS", "OOS", "FULL"):
            self._fit(f"P_mainDFE_{pn}", period=pn, date_fe=True)
            for g, lab in SIZE.items():
                self._fit(f"P_sizeDFE_{lab}_{pn}", df=evs[evs["size_grp"] == g], period=pn, date_fe=True)
            L = self.monthly[f"P_sizeDFE_large_{pn}"].set_index("ym")
            S = self.monthly[f"P_sizeDFE_small_{pn}"].set_index("ym")
            P5[f"{pn}_dateFE"] = {k: medlib.nw(L[k] - S[k]) for k in ("ind", "a", "b", "c")}

        prim = {"P1_total_c": self.results["P_main_IS"]["c"]["p"], "P2_a_path": self.results["P_main_IS"]["a"]["p"],
                "P3_b_path": self.results["P_main_IS"]["b"]["p"], "P4_indirect": self.results["P_main_IS"]["ind"]["p"],
                "P5_size_diff": P5["IS"]["ind"]["p"]}
        HOLM = {k: dict(p=prim[k], p_holm=v) for k, v in medlib.holm(prim).items()}

        # 檢定力與等價（P4，樣本內）
        s = self.results["P_main_IS"]
        se = s["ind"]["se"]
        c_is = s["c"]["mean"]
        margin = 0.01 * c_is
        z_lo = (s["ind"]["mean"] + margin) / se
        z_hi = (margin - s["ind"]["mean"]) / se
        POWER = dict(se_ind=se, mde80=2.8 * se, mde80_share_of_c=2.8 * se / c_is,
                     ci90_nw=[s["ind"]["mean"] - 1.645 * se, s["ind"]["mean"] + 1.645 * se],
                     tost_margin=margin, tost_p=float(max(stats.norm.sf(z_lo), stats.norm.sf(z_hi))),
                     a_ci95=[s["a"]["mean"] - 1.96 * s["a"]["se"], s["a"]["mean"] + 1.96 * s["a"]["se"]],
                     b_ci95=[s["b"]["mean"] - 1.96 * s["b"]["se"], s["b"]["mean"] + 1.96 * s["b"]["se"]],
                     b_needed_for_10pct=0.10 * c_is / s["a"]["mean"],
                     b_needed_for_10pct_at_a_upper=0.10 * c_is / (s["a"]["mean"] + 1.96 * s["a"]["se"]))
        # 樣本內外差異（b、間接效果）
        BREAK = {}
        for k in ("b", "ind", "a", "c"):
            i_, o_ = self.results["P_main_IS"][k], self.results["P_main_OOS"][k]
            d = o_["mean"] - i_["mean"]
            t = d / np.sqrt(i_["se"] ** 2 + o_["se"] ** 2)
            BREAK[k] = dict(diff=d, t=t, p=2 * stats.norm.sf(abs(t)))
        self.sample = evs
        self.primary_checks = dict(holm=HOLM, P5=P5, power=POWER, breaks=BREAK)
        return self.primary_table()

    def primary_table(self):
        return pd.DataFrame([self._row(k) for k in self.results if k.startswith(("P_main", "P_size"))])

    def compare_mediators(self):
        ev = self.events
        print("B. M definitions", flush=True)
        MDEF = [
            ("Mmin_post", "wz", None, "主要：三法人 z 取最小（從未交易 z=0）"),
            ("Mmin_post_nan", "wz", None, "z 取最小，從未交易 → 缺漏"),
            ("Mmin_post", "wz", "eligible3", "z 取最小，限三法人過去 120 日都有交易"),
            ("Msum_post", "wz", None, "三法人 z 相加"),
            ("Mmin_post_h30", "wz", None, "z 取最小，比較窗口 30 日"),
            ("MminFT_post", "wz", None, "外資＋投信 z 取最小（排除自營商）"),
            ("Mmin_clip", "wz", None, "z 截在 ±3 後取最小"),
            ("Mmin_post", "wz", "trust_active", "z 取最小，限投信過去 120 日有交易"),
            ("Mtier_post", "wz", None, "強度分級 0–3（D1：一般／中度／強度）"),
            ("Mbin_post", "wz", None, "三者窗口淨買皆 > 0（0/1）"),
            ("Ncnt_post", "wz", None, "淨買超法人個數（0–3）"),
            ("Sraw_post", "rank", None, "原始買超強度合計（÷ 20 日均量，排名）"),
            ("SHsum_post", "rank", None, "買超 ÷ 流通股數合計（排名）"),
            ("S5_F", "rank", None, "外資原始強度（排名）"),
            ("S5_T", "rank", None, "投信原始強度（排名）"),
            ("S5_D", "rank", None, "自營商原始強度（排名）"),
        ]
        mdef_rows = []
        for mv, tf, filt, label in MDEF:
            for pn in ("IS", "OOS"):
                df = ev[ev[filt]] if filt else ev
                for dfe in (False, True):
                    nm = f"Mdef_{mv}{'_' + filt if filt else ''}_{pn}{'_DFE' if dfe else ''}"
                    self._fit(nm, df=df, m=mv, period=pn, mx=tf, date_fe=dfe)
                    r = self._row(nm)
                    r.update(M=mv, filter=filt or "", transform=tf, label=label, period=pn, date_fe=dfe)
                    mdef_rows.append(r)
        table = pd.DataFrame(mdef_rows)
        table.to_csv(os.path.join(self.out_dir, "v2_M_definitions.csv"), index=False, encoding="utf-8-sig")
        return table

    def compare_windows(self):
        print("C. designs", flush=True)
        CL = ["logmc_L", "bm_L", "mom", "rev_L"]      # 設計 L：市值、淨值市價比用 d−11（月底可能落在窗口內）；反轉用 d−31→d−11
        design_rows = []
        DES = [
            ("C_mech", dict(m="Mmin_post", y="Y_C"), "M d1–d5，Y d1–d25（同期，含 M 窗口）"),
            ("C_mech_raw", dict(m="Sraw_post", y="Y_C", mx="rank"), "同上，M 用原始強度"),
            ("CON_min", dict(m="Mmin_con", y="Y_P"), "M 與 Y 都在 d6–d25（同期，描述）"),
            ("CON_raw", dict(m="Sraw_con", y="Y_P", mx="rank"), "同上，M 用原始強度"),
            ("D0_min", dict(m="Mmin_d0", y="Y_d0"), "公布當天起算：M d0–d4，Y d−1 收盤 → d24"),
            ("D0_raw", dict(m="Sraw_d0", y="Y_d0", mx="rank"), "同上，M 用原始強度"),
            ("L1_runup", dict(m="Mmin_pre", y="Y_pre", controls=CL), "公布前：X → M_pre(d−10..d−1) → Y_pre(d−10..d−1)"),
            ("L1_runup_raw", dict(m="Sraw_pre", y="Y_pre", controls=CL, mx="rank"), "同上，M 用原始強度"),
            ("L2_post", dict(m="Mmin_pre", y="Y_C", controls=CL), "控制公布前買超後，X 對公布後 d1–d25 報酬"),
            ("L2_post_raw", dict(m="Sraw_pre", y="Y_C", controls=CL, mx="rank"), "同上，M 用原始強度"),
            ("P_h5", dict(y="Y_P5"), "主要 M，Y d6–d10"),
            ("P_h60", dict(y="Y_P60", lag=6), "主要 M，Y d6–d65"),
            ("crowd", dict(y="Y_crowd", lag=6), "擁擠：主要 M 對 d26–d65"),
            ("crowd_raw", dict(m="Sraw_post", y="Y_crowd", lag=6, mx="rank"), "擁擠：原始強度對 d26–d65"),
        ]
        for nm, kw, label in DES:
            for pn in ("IS", "OOS"):
                for dfe in (False, True):
                    key = f"{nm}_{pn}{'_DFE' if dfe else ''}"
                    self._fit(key, period=pn, date_fe=dfe, **kw)
                    r = self._row(key)
                    r.update(design=nm, period=pn, label=label, date_fe=dfe)
                    design_rows.append(r)
        table = pd.DataFrame(design_rows)
        table.to_csv(os.path.join(self.out_dir, "v2_designs.csv"), index=False, encoding="utf-8-sig")
        return table

    def check_robustness(self):
        ev = self.events
        print("D. robustness", flush=True)
        evd = ev.copy()
        cause = evd["delist_in_P"] & (evd["delist_label"] == "cause")
        evd.loc[cause, "Y_P"] = (1 + evd.loc[cause, "Y_P"] / 100) * 0.7 * 100 - 100
        evw = ev.copy()
        evw["Y_P"] = evw.groupby("ym")["Y_P"].transform(lambda s: s.clip(s.quantile(0.01), s.quantile(0.99)))
        evp = ev.copy()
        evp["M_shuf"] = evp.groupby("ym")["Mmin_post"].transform(lambda s: pd.Series(self.rng.permutation(s.to_numpy()), index=s.index))
        evb = ev.copy()                                    # 淨值缺漏者（多為下市股）補當月中位數並加缺漏虛擬變數
        evb["bm_miss"] = evb["bm"].isna().astype(float)
        evb["bm"] = evb["bm"].fillna(evb.groupby("ym")["bm"].transform("median"))
        evbd = evb.copy()
        cz = evbd["delist_in_P"] & (evbd["delist_label"] == "cause")
        evbd.loc[cz, "Y_P"] = (1 + evbd.loc[cz, "Y_P"] / 100) * 0.7 * 100 - 100
        ROB = [
            ("rob_ctrlYM", dict(controls=medlib.CONTROLS + ["Y_M"]), "控制 d1–d5 報酬"),
            ("rob_noFE", dict(ind_fe=False), "不放產業虛擬變數"),
            ("rob_noQ", dict(df=ev[~ev["qmonth"]]), "排除季報公布月"),
            ("rob_delist30", dict(df=evd), "因故下市者窗口報酬再扣 30%"),
            ("rob_Ywin", dict(df=evw), "Y 每月 1%/99% 縮尾"),
            ("rob_placebo", dict(df=evp, m="M_shuf"), "安慰劑：M 月內打亂"),
            ("rob_bmfill", dict(df=evb, extra_dummies=("bm_miss",)), "淨值缺漏補中位數＋虛擬變數（留住下市股）"),
            ("rob_bmfill_delist30", dict(df=evbd, extra_dummies=("bm_miss",)), "淨值補值（留住下市股）＋因故下市者再扣 30%"),
            ("rob_mktadj", dict(y="Y_P_adj"), "市場調整報酬"),
            ("rob_trunc_next", dict(y="Y_Pnx"), "報酬截斷到下一次營收公布前一日"),
            ("rob_nolimit", dict(df=ev[~ev["limit_d1_d6"]]), "排除 d1–d6 碰到漲跌停"),
            ("rob_dateFE", dict(date_fe=True), "加公布時點（d1 日期）固定效果"),
            ("rob_nozerovol", dict(df=ev[ev["vol_d6"] > 0]), "排除 d6 成交量為 0（進場價無人成交）"),
            ("rob_norestated", dict(df=ev[ev["hist_restated"].fillna(0) == 0]), "排除歷史月份公布日晚於 A 的事件"),
            ("rob_lag12", dict(df=ev[ev["lag"] <= 12]), "只留月底後 12 天內公布者"),
            ("rob_rankX", dict(xx="rank"), "X 用排名"),
            ("rob_Xv1", dict(x="X_v1"), "X 用 v1（未做公布日遮罩）"),
            ("rob_yscale", dict(yscale=True), "Y 每月標準化（各月等精度）"),
            ("rob_pre2015", dict(df=ev[ev["ym"] <= "201505"]), "2013-01–2015-05（漲跌幅 7%）"),
            ("rob_post2015", dict(df=ev[ev["ym"] >= "201506"]), "2015-06 起（漲跌幅 10%）"),
        ]
        rob_rows = []
        for nm, kw, label in ROB:
            for pn in ("IS", "OOS"):
                if nm in ("rob_pre2015",) and pn == "OOS":
                    continue
                self._fit(f"{nm}_{pn}", period=pn, **kw)
                r = self._row(f"{nm}_{pn}")
                r.update(check=nm, period=pn, label=label)
                rob_rows.append(r)
        for L in (2, 6):
            for pn in ("IS", "OOS"):
                s_ = medlib.summarize(self.monthly[f"P_main_{pn}"], lag=L, boot=False)
                rob_rows.append(dict(spec=f"NW{L}_{pn}", check=f"NW{L}", period=pn, label=f"Newey-West {L} 期",
                                     **{k: s_[k]["mean"] for k in ("c", "a", "b", "cp", "ind")},
                                     **{f"{k}_t": s_[k]["t"] for k in ("c", "a", "b", "cp", "ind")}))
        table = pd.DataFrame(rob_rows)
        table.to_csv(os.path.join(self.out_dir, "v2_robustness.csv"), index=False, encoding="utf-8-sig")
        return table

    def run_diagnostics(self):
        ev, evs = self.events, self.sample
        try:
            POOLED = pooled_twoway(ev)
        except Exception as e:
            POOLED = f"failed: {e}"

        # =========================================================== E. 交乘與雙重排序
        print("E. interaction & double sort", flush=True)
        for pn in ("IS", "OOS"):
            self._fit(f"P_interact_{pn}", period=pn, interact=True)
            self._fit(f"P_interact_raw_{pn}", m="Sraw_post", mx="rank", period=pn, interact=True)
        INTER = {k: {kk: self.results[k][kk] for kk in ("int_xm", "int_b", "int_cp")} for k in self.results if k.startswith("P_interact")}
        for m in ("Mmin_post", "Sraw_post", "Mbin_post", "Ncnt_post"):
            mean, tstat, n = double_sort(ev, m, self.rng)
            with open(os.path.join(self.out_dir, f"v2_doublesort_{m}.csv"), "w", encoding="utf-8-sig") as f:
                f.write("# mean Y_P (%) by X quintile (rows) x M group (cols), IS\n")
                mean.round(3).to_csv(f)
                f.write("# NW t of cell mean\n")
                tstat.round(2).to_csv(f)
                f.write("# avg firms per month per cell\n")
                n.round(1).to_csv(f)

        # =========================================================== F. 單因子、交易成本
        print("F. single factor", flush=True)
        RT = 2 * 0.1425 + 0.3                          # D8：來回成本 0.585%

        sf_rows = []
        for f, y in (("X", "Y_P"), ("X", "Y_P_adj"), ("X", "Y_Pnx"), ("X", "Y_C"), ("Mmin_post", "Y_P"), ("Sraw_post", "Y_P"),
                     ("Sraw_pre", "Y_C"), ("Mmin_pre", "Y_C")):
            for pn in ("IS", "OOS"):
                for grp in (None, 0, 1, 2):
                    d = medlib.sub(evs if grp is not None else ev, PER[pn])
                    if grp is not None:
                        d = d[d["size_grp"] == grp]
                    ic = rank_ic(d, f, y)
                    qt = quint(d, f, y, self.rng)
                    ls, lo = medlib.nw(qt["Q5_Q1"]), medlib.nw(qt["Q5_all"])
                    sf_rows.append(dict(factor=f, ret=y, period=pn, size="all" if grp is None else SIZE[grp], months=len(ic),
                                        IC=ic.mean(), ICIR=ic.mean() / ic.std(), IC_pos=(ic > 0).mean(), IC_t=medlib.nw(ic)["t"],
                                        **{f"Q{k}": qt[f"Q{k}"].mean() for k in range(1, 6)},
                                        Q5_Q1=ls["mean"], Q5_Q1_t=ls["t"], Q5_Q1_net=ls["mean"] - 2 * RT,
                                        Q5_long=qt["Q5"].mean(), Q5_long_net=qt["Q5"].mean() - RT,
                                        Q5_minus_all=lo["mean"], Q5_minus_all_t=lo["t"]))
        pd.DataFrame(sf_rows).to_csv(os.path.join(self.out_dir, "v2_single_factor.csv"), index=False, encoding="utf-8-sig")

        # 公布延遲與驚喜（好消息早公布？）
        lagc = medlib.sub(ev, medlib.FULL).groupby("ym").apply(lambda g: stats.spearmanr(g["lag"], g["X"], nan_policy="omit").statistic)
        LAGX = medlib.nw(lagc)

        # Chen & Yu 對照（計畫 6：設計 C 的 Y_C；另附 Y_CY）
        for y in ("Y_C", "Y_CY"):
            self._fit(f"ChenYu_{y}", y=y, df=ev[(ev["ym"] >= "201301") & (ev["ym"] <= "201512")], period="IS")
        CHENYU = {y: dict(c=self.results[f"ChenYu_{y}"]["c"], months=self.results[f"ChenYu_{y}"]["months"]) for y in ("Y_C", "Y_CY")}

        print("placebo permutations", flush=True)
        PERM = {pn: perm_placebo(medlib.sub(ev, PER[pn])) for pn in ("IS", "OOS")}
        self.diagnostics = dict(pooled=POOLED, interaction=INTER, chenyu=CHENYU, permutation=PERM)
        self.lag_x = LAGX

    def write_results(self):
        ev, evs = self.events, self.sample
        # =========================================================== G. BH（只含間接效果）
        fam = []
        for k, s_ in self.results.items():
            if k.startswith(("P_interact", "rob_placebo")):
                continue
            fam.append(dict(spec=k, ind=s_["ind"]["mean"], t=s_["ind"]["t"], p=s_["ind"]["p"],
                            boot_p=s_.get("boot", {}).get("ind_p"), prop=s_["prop_mediated"]))
        fam = pd.DataFrame(fam)
        fam = fam[~fam["spec"].isin(["P_main_IS"])]                       # 主要檢定已在 Holm 家族
        fam = fam.assign(_k=fam["ind"].round(10).astype(str) + "|" + fam["t"].round(6).astype(str))
        fam = fam.drop_duplicates("_k").drop(columns="_k")                 # 完全相同的估計只留一個
        fam["q_BH"] = medlib.bh(fam["p"])
        fam["abs_t_gt3"] = fam["t"].abs() > 3
        fam.sort_values("p").to_csv(os.path.join(self.out_dir, "v2_BH_indirect.csv"), index=False, encoding="utf-8-sig")

        # =========================================================== 描述統計
        desc_cols = ["X", "Mmin_post", "Sraw_post", "Msum_post", "Ncnt_post", "Mbin_post", "Y_P", "Y_Pnx", "Y_P_adj", "Y_C",
                     "logmc", "bm", "mom", "rev1m", "lag"]
        d_ = medlib.sub(ev, medlib.IS)
        desc = d_[desc_cols].describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]).T
        desc["share_exact_zero"] = (d_[desc_cols] == 0).mean()
        desc.to_csv(os.path.join(self.out_dir, "v2_describe.csv"), encoding="utf-8-sig")
        self.sample_diagnostics = dict(
            eligible3_share_IS=float(d_["eligible3"].mean()),
            eligible3_by_size=evs[(evs["ym"] <= medlib.IS[1])].groupby("size_grp")["eligible3"].mean().rename(SIZE).to_dict(),
            zero_share_by_size=evs[(evs["ym"] <= medlib.IS[1])].assign(z0=lambda x: x["Mmin_post"] == 0).groupby("size_grp")["z0"].mean().rename(SIZE).to_dict(),
            next_ann_in_window_share=float(d_["next_in_P"].mean()),
            limit_share=float(d_["limit_d1_d6"].mean()),
            delisted_share_events=float(d_["ever_delisted"].mean()),
            delisted_share_regsample=float(evs[evs["ym"] <= medlib.IS[1]]["ever_delisted"].mean()),
            lag_X_spearman=self.lag_x,
        )

        main = self.primary_table()
        main.to_csv(os.path.join(self.out_dir, "v2_main.csv"), index=False, encoding="utf-8-sig")
        for k in ("P_main_IS", "P_main_OOS", "P_main_FULL"):
            self.monthly[k].to_csv(os.path.join(self.out_dir, f"v2_monthly_{k}.csv"), index=False)
        payload = dict(
            **self.primary_checks,
            pooled=self.diagnostics["pooled"],
            interaction=self.diagnostics["interaction"],
            diag=self.sample_diagnostics,
            chenyu=self.diagnostics["chenyu"],
            permutation=self.diagnostics["permutation"],
            mainDFE={k: v for k, v in self.results.items() if k.startswith("P_mainDFE")},
            main={k: v for k, v in self.results.items() if k.startswith("P_main")},
        )
        with (self.out_dir / "v2_results.json").open("w", encoding="utf-8") as f:
            json.dump(medlib.clean(payload), f, ensure_ascii=False, indent=1)
        return main


def main():
    warnings.filterwarnings("ignore")
    analysis = MediationAnalysis(Path(__file__).resolve().parent / "out")
    analysis.fit_primary()
    mdef = analysis.compare_mediators()
    designs = analysis.compare_windows()
    robustness = analysis.check_robustness()
    analysis.run_diagnostics()
    main = analysis.write_results()
    with pd.option_context("display.width", 250):
        cols = ["spec", "months", "avg_n", "c", "c_t", "a", "a_t", "b", "b_t", "ind", "ind_t", "prop", "prop_lo", "prop_hi", "boot_p"]
        print(main[cols].round(4).to_string(index=False))
        print(mdef[["M", "filter", "period"] + cols[1:]].round(4).to_string(index=False))
        print(designs[cols].round(4).to_string(index=False))
        print(robustness[["spec", "c", "c_t", "a", "a_t", "b", "b_t", "ind", "ind_t"]].round(4).to_string(index=False))
        details = dict(
            **analysis.primary_checks,
            interaction=analysis.diagnostics["interaction"],
            diag=analysis.sample_diagnostics,
            pooled=analysis.diagnostics["pooled"],
        )
        print(json.dumps(medlib.clean(details), indent=1, ensure_ascii=False))
        print("done")


if __name__ == "__main__":
    main()
