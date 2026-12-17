# -*- coding: utf-8 -*-
"""營收驚喜因子回測（事件驅動、日頻、日曆時間組合）。讀 out/events_v2.parquet 與原始股價；輸出 out/bt_*。

從統計到交易的三個轉換：
1. 訊號可知時點：X 在公布日 A 才知道 → 最早 d1 開盤進場；加法人濾網（M = d1–d5 買超）→ 最早 d6 開盤進場。
2. 不用「同月全部公司排名」（公司 1–10 號陸續公布，排名會偷看未來）→ 用固定門檻 X ≥ 1
   （X 已是相對自身過去 12 個月的 z 分數）；另做「上個營收月 X 第 80 百分位」門檻對照。
3. 事件 → 每日組合：每筆訊號進場時配一份固定資金（NAV ÷ K，K = 過去一年平均同時持股數），買進持有到出場、
   不再平衡；閒置現金賺無風險利率。逐日記帳得到淨值曲線。
   （不用「每天把所有持股調回等權」：公司集中在 1–10 號公布，持股數幾天內從百檔跳到數百檔，
   每天再平衡會產生大量不必要的交易，換手和成本都被高估。）

策略（參數事先固定，不以樣本外調整）：
S1  d1 開盤進場、X ≥ 1、持有 20 個交易日或到下次公布前一日（取早者）
S1p 同 S1，門檻改用上個營收月 X 的第 80 百分位
S2  d6 開盤進場、X ≥ 1、d25 收盤出場（= 統計設計的 Y_P 窗口）
S3  同 S2，且 Mmin_post > 0（三大法人公布後 5 日同步買超）
S4  同 S2，且 Mmin_post ≤ 0
S5  多空：多 X ≥ 1、空 X ≤ −1，進出場同 S1（台股放空受限，僅供理論參考）
成本：買 0.1425%、賣 0.1425% + 證交稅 0.3%；基準：股票池（非金融上市櫃）等權指數。
"""
import os
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import statsmodels.api as sm

PX_START = "20110101"            # 與 build_panel_v2.py 相同，事件表的 i1/inx 才對得上
CODE_RE = r"[1-9]\d{3}"
EXCL_IND = {"17", "91"}
FEE, TAX = 0.001425, 0.003
BUY_C, SELL_C = FEE, FEE + TAX   # 單邊成本
THR, HOLD = 1.0, 20
PERIODS = {"IS": ("2013-01-01", "2020-12-31"), "OOS": ("2021-01-01", "2099-12-31"), "FULL": ("2013-01-01", "2099-12-31")}


@dataclass(frozen=True)
class BacktestInputs:
    events: pd.DataFrame
    calendar: pd.DatetimeIndex
    open_prices: np.ndarray
    close_prices: np.ndarray
    close_returns: np.ndarray
    intraday_returns: np.ndarray
    limit_open: np.ndarray
    risk_free: np.ndarray
    market_returns: np.ndarray


def log(*a):
    print(*a, flush=True)


def load_inputs(data_dir, out_dir):
    """Load the event panel and the market data used to simulate fills and returns."""
    # ---------------------------------------------------------------- 股價（與 build_panel_v2.py 同樣的篩選與日曆）
    px = ds.dataset(os.path.join(data_dir, "adj_price.parquet")).to_table(
        columns=["公司簡稱", "年月日", "開盤價(元)", "收盤價(元)", "市值(百萬元)", "市場別", "TSE 產業別"],
        filter=ds.field("年月日") >= PX_START).to_pandas()
    px = px[px["公司簡稱"].str.fullmatch(CODE_RE)]
    px = px[px["市場別"].isin(["TSE", "OTC"])]
    px["date"] = pd.to_datetime(px["年月日"], format="%Y%m%d")
    px = px.drop(columns="年月日").rename(columns={"公司簡稱": "code"})
    cal = pd.DatetimeIndex(np.sort(px["date"].unique()))
    codes = np.sort(px["code"].unique())
    T, N = len(cal), len(codes)
    log("calendar", cal[0].date(), cal[-1].date(), T, "days,", N, "codes")


    def wide(col):
        w = px.drop_duplicates(["date", "code"], keep="last").pivot(index="date", columns="code", values=col)
        return w.reindex(index=cal, columns=codes).astype("float32")


    O = wide("開盤價(元)")
    C = wide("收盤價(元)")
    fin_codes = set(px.loc[px["TSE 產業別"].isin(EXCL_IND), "code"].unique())
    del px
    O = O.where(O > 0)
    C = C.where(C > 0)
    Cf = C.ffill()                                   # 停牌／下市後價格延續 → 報酬 0（下市＝以最後收盤出場）
    Oa, Ca = O.to_numpy(), Cf.to_numpy()
    R_cc = (Cf / Cf.shift(1) - 1).to_numpy()         # 收盤 → 收盤
    R_oc = (Cf / O - 1).to_numpy()                   # 進場日：開盤 → 收盤
    R_cc = np.nan_to_num(R_cc, nan=0.0)
    R_oc = np.nan_to_num(R_oc, nan=0.0)

    # 基準：與 build_panel_v2.py 的 mkt_ret 相同定義
    R1 = (C / Cf.shift(1) - 1)
    R1 = R1.where(R1.abs() < 0.5)
    nonfin = [c not in fin_codes for c in codes]
    mkt = R1.loc[:, nonfin].mean(axis=1).fillna(0).to_numpy()
    del R1, C

    lim_thr = np.where(cal < pd.Timestamp("2015-06-01"), 0.065, 0.095)
    gap_up = Oa / np.vstack([np.full((1, N), np.nan), Ca[:-1]]) - 1   # 開盤相對前一日收盤
    LIM_OPEN = gap_up >= lim_thr[:, None]            # 開盤已漲停 → 買不到

    rf = pd.read_csv(os.path.join(data_dir, "riskfree_monthly.csv"))
    rf["ym"] = pd.to_datetime(rf["ym"]).dt.to_period("M")
    rf_d = pd.Series(cal.to_period("M")).map(rf.set_index("ym")["rf_monthly"]).ffill().to_numpy() / 21.0

    # ---------------------------------------------------------------- 事件
    ev = pd.read_parquet(os.path.join(out_dir, "events_v2.parquet"),
                         columns=["code", "ym", "A", "A_next", "i1", "X", "Mmin_post", "Y_P"])
    col_ix = {c: k for k, c in enumerate(codes)}
    ev["j"] = ev["code"].map(col_ix)
    ev = ev[ev["j"].notna() & ev["X"].notna()].copy()
    ev["j"] = ev["j"].astype(int)
    # 確認日曆與 build_panel 一致：d1 = 公布日之後第一個交易日
    ok = ev["i1"] < T
    assert (cal[ev.loc[ok, "i1"].to_numpy()] > ev.loc[ok, "A"].to_numpy()).all()
    assert (cal[ev.loc[ok, "i1"].to_numpy() - 1] <= ev.loc[ok, "A"].to_numpy()).all()
    # 下一次公布前最後一個交易日（與 build_panel_v2.py 的 inx 同定義；事件表沒有存這欄）
    nA = ev["A_next"].to_numpy()
    cal_np = cal.to_numpy()
    ev["inx"] = np.where(pd.isna(nA), 10 ** 9,
                         np.searchsorted(cal_np, np.where(pd.isna(nA), cal_np[-1], nA), side="left") - 1)
    log("events with X:", len(ev))

    # 上個營收月 X 的第 80 百分位（S1p）
    q80 = ev.groupby("ym")["X"].quantile(0.8)
    prev_ym = (pd.PeriodIndex(ev["ym"], freq="M") - 1).strftime("%Y%m")
    ev["thr_p80"] = q80.reindex(prev_ym).to_numpy()

    return BacktestInputs(ev, cal, Oa, Ca, R_cc, R_oc, LIM_OPEN, rf_d, mkt)


def make_trades(inputs, mask, entry_off, exit_off, cap_next):
    """回傳交易表：j、進場列 e、出場列 x（含）。"""
    T = len(inputs.calendar)
    Oa, Ca = inputs.open_prices, inputs.close_prices
    d = inputs.events[mask]
    e = d["i1"].to_numpy() + entry_off
    x = d["i1"].to_numpy() + exit_off
    if cap_next:
        x = np.minimum(x, d["inx"].to_numpy())
    x = np.minimum(x, T - 1)
    j = d["j"].to_numpy()
    keep = (e < T) & (x >= e)
    t = pd.DataFrame({"j": j[keep], "e": e[keep], "x": x[keep], "Y_P": d["Y_P"].to_numpy()[keep]})
    t = t[np.isfinite(Oa[t["e"], t["j"]])]                       # 進場日沒有開盤價 → 無法成交
    t["limit_open"] = inputs.limit_open[t["e"], t["j"]]
    t["ret"] = Ca[t["x"], t["j"]] / Oa[t["e"], t["j"]] - 1      # 買進持有的單筆報酬
    return t


def _sim(inputs, tr, K, with_cost):
    """逐日模擬：進場時每筆配 NAV/K 的資金（現金不足就按比例縮小、不加槓桿），之後買進持有、不再平衡；
    出場日收盤賣出；閒置現金賺無風險利率。"""
    T = len(inputs.calendar)
    e, x, j = tr["e"].to_numpy(), tr["x"].to_numpy(), tr["j"].to_numpy()
    n = len(tr)
    by_e = pd.Series(np.arange(n)).groupby(e).apply(np.asarray).to_dict()
    by_x = pd.Series(np.arange(n)).groupby(x).apply(np.asarray).to_dict()
    bc, sc = (BUY_C, SELL_C) if with_cost else (0.0, 0.0)
    val = np.zeros(n)
    active = np.zeros(n, dtype=bool)
    cash, nav_prev = 1.0, 1.0
    ret, turn, nh, inv = (np.zeros(T) for _ in range(4))
    for t in range(T):
        cash *= 1 + inputs.risk_free[t]
        buys = 0.0
        new = by_e.get(t)
        if new is not None:
            size = nav_prev / K[t]
            need = size * len(new) * (1 + bc)
            if need > cash:
                size = cash / (len(new) * (1 + bc))
            val[new] = size
            cash -= size * len(new) * (1 + bc)
            buys = size * len(new)
            active[new] = True
        ids = np.flatnonzero(active)
        if len(ids):
            isnew = e[ids] == t
            r = np.where(isnew, inputs.intraday_returns[t, j[ids]], inputs.close_returns[t, j[ids]])
            val[ids] *= 1 + r
        sells = 0.0
        out = by_x.get(t)
        if out is not None:
            sells = val[out].sum()
            cash += sells * (1 - sc)
            val[out] = 0.0
            active[out] = False
        held = val[active].sum()
        nav = cash + held
        ret[t] = nav / nav_prev - 1
        turn[t] = (buys + sells) / 2 / nav_prev
        nh[t] = active.sum()
        inv[t] = held / nav
        nav_prev = nav
    return ret, turn, nh, inv


def portfolio(inputs, tr):
    """實務版組合：固定資金切片、買進持有。切片數 K = 過去一年（不含當天）平均同時持股數，只用過去資訊。"""
    tr = tr[~tr["limit_open"]].reset_index(drop=True)
    T = len(inputs.calendar)
    cnt = np.zeros(T + 1)
    np.add.at(cnt, tr["e"].to_numpy(), 1)
    np.add.at(cnt, tr["x"].to_numpy() + 1, -1)
    cnt = pd.Series(np.cumsum(cnt)[:T])
    K = cnt.where(cnt > 0).rolling(252, min_periods=20).mean().shift(1)
    K = K.bfill().clip(lower=10).to_numpy()            # 最初一年沒有歷史：用第一個可得值（只影響 2013 年初）
    g, turn, nh, inv = _sim(inputs, tr, K, False)
    nt, _, _, _ = _sim(inputs, tr, K, True)
    return pd.DataFrame({"gross": g, "cost": g - nt, "turnover": turn, "n_hold": nh, "invested": inv}, index=inputs.calendar)


def nw_reg(y, x=None, lag=5):
    Xm = np.ones((len(y), 1)) if x is None else sm.add_constant(x)
    return sm.OLS(y, Xm).fit(cov_type="HAC", cov_kwds={"maxlags": lag})


def stats_of(r, rf_, mk, turnover, n_hold, invested, trades=None):
    ex = r - rf_
    eq = np.cumprod(1 + r)
    dd = eq / np.maximum.accumulate(eq) - 1
    end = int(np.argmin(dd))
    start = int(np.argmax(eq[:end + 1])) if end > 0 else 0
    reg = nw_reg(ex, mk - rf_)
    act_ret = r - mk
    out = dict(ann_ret=eq[-1] ** (252 / len(r)) - 1, ann_vol=r.std() * np.sqrt(252),
               sharpe=ex.mean() / ex.std() * np.sqrt(252) if ex.std() > 0 else np.nan,
               mdd=dd.min(), mdd_from=str(start), mdd_to=str(end),
               alpha_ann=reg.params[0] * 252, alpha_t=reg.tvalues[0], beta=reg.params[1],
               IR=act_ret.mean() / act_ret.std() * np.sqrt(252), turnover_ann=turnover.mean() * 252,
               avg_hold=n_hold.mean(), invested=invested.mean())
    if trades is not None and len(trades):
        out.update(n_trades=len(trades), win_rate=(trades["ret"] > 0).mean(), avg_trade=trades["ret"].mean(),
                   avg_trade_net=trades["ret"].mean() - BUY_C - SELL_C)
    return out


def run_period_stats(inputs, name, pf, trades, weight):
    cal, rf_d, mkt = inputs.calendar, inputs.risk_free, inputs.market_returns
    rows = []
    for pn, (a, b) in PERIODS.items():
        m = (cal >= a) & (cal <= b)
        pfm = pf.loc[m]
        tm = None
        if trades is not None:
            tdate = cal[trades["e"].to_numpy()]
            tm = trades[(tdate >= a) & (tdate <= b) & ~trades["limit_open"]]
        for kind, r in (("gross", pfm["gross"].to_numpy()), ("net", (pfm["gross"] - pfm["cost"]).to_numpy())):
            s = stats_of(r, rf_d[m], mkt[m], pfm["turnover"].to_numpy(), pfm["n_hold"].to_numpy(),
                         pfm["invested"].to_numpy(), tm)
            if name.startswith("benchmark"):
                s["alpha_ann"] = s["alpha_t"] = s["IR"] = np.nan
            s["mdd_from"] = str(cal[m][int(s["mdd_from"])].date())
            s["mdd_to"] = str(cal[m][int(s["mdd_to"])].date())
            rows.append(dict(strategy=name, weight=weight, period=pn, cost=kind, **s))
    return rows


def strategy_rules(events):
    """Return the entry mask and session offsets for each long-only strategy."""
    X, Mm = events["X"], events["Mmin_post"]
    return {
        "S1_d1_X>=1":        (X >= THR, 0, HOLD - 1, True),
        "S1p_d1_X>=prevP80": (X >= events["thr_p80"], 0, HOLD - 1, True),
        "S2_d6_X>=1":        (X >= THR, 5, 24, False),
        "S3_d6_X>=1_M>0":    ((X >= THR) & (Mm > 0), 5, 24, False),
        "S4_d6_X>=1_M<=0":   ((X >= THR) & (Mm <= 0), 5, 24, False),
    }


def build_trades(inputs, rules):
    trades = {}
    for name, (mask, entry, exit_, cap_next) in rules.items():
        tr = make_trades(inputs, mask.to_numpy(), entry, exit_, cap_next)
        trades[name] = tr
        log(name, "trades", len(tr), "limit-up skipped", int(tr["limit_open"].sum()))

    events = inputs.events
    trades["S5_longshort"] = make_trades(inputs, (events["X"] <= -THR).to_numpy(), 0, HOLD - 1, True)
    rng = np.random.default_rng(20261211)
    shuffled = events.groupby("ym")["X"].transform(
        lambda s: pd.Series(rng.permutation(s.to_numpy()), index=s.index)
    )
    trades["S1_random"] = make_trades(inputs, (shuffled >= THR).to_numpy(), 0, HOLD - 1, True)
    return trades


def combine_portfolios(inputs, portfolios):
    """Add the long-short comparison and the equal-weight benchmark."""
    daily = {f"{name}|ew": pf for name, pf in portfolios.items()}
    long, short = portfolios["S1_d1_X>=1"], portfolios["S5_longshort"]
    daily["S5_longshort|ew"] = pd.DataFrame({
        "gross": long["gross"] - short["gross"] + inputs.risk_free,
        "cost": long["cost"] + short["cost"],
        "turnover": long["turnover"] + short["turnover"],
        "n_hold": long["n_hold"] + short["n_hold"],
        "invested": long["invested"] + short["invested"],
    })
    daily["benchmark|ew"] = pd.DataFrame({
        "gross": inputs.market_returns, "cost": 0.0, "turnover": 0.0, "n_hold": 0, "invested": 1.0,
    }, index=inputs.calendar)
    return daily


def write_results(inputs, trades, daily, out_dir):
    """Check the event returns and save the tables and figures."""
    cal, rf_d = inputs.calendar, inputs.risk_free
    rows = []
    for key, pf in daily.items():
        name = key.removesuffix("|ew")
        tr = trades.get(name) if name != "S5_longshort" else None
        if name == "benchmark":
            name = "benchmark_EW_universe"
        rows.extend(run_period_stats(inputs, name, pf, tr, "ew"))
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(out_dir, "bt_summary.csv"), index=False, encoding="utf-8-sig")

    # ---------------------------------------------------------------- 驗證
    t2 = trades["S2_d6_X>=1"]
    v = t2[np.isfinite(t2["Y_P"]) & (t2["x"] < len(cal) - 1)]
    gap = np.abs(v["ret"] - v["Y_P"]).max()
    log(f"[check] S2 單筆報酬 vs 事件表 Y_P：最大差距 {gap:.2e}（n={len(v)}）")
    assert gap < 1e-5

    # 每年報酬（扣成本、等權）
    yr = {}
    for k in ("S1_d1_X>=1|ew", "S2_d6_X>=1|ew", "S3_d6_X>=1_M>0|ew", "S4_d6_X>=1_M<=0|ew", "S5_longshort|ew",
              "benchmark|ew"):
        pf = daily[k]
        r = (pf["gross"] - pf["cost"])
        r = r[r.index >= "2013-01-01"]
        yr[k.split("|")[0]] = (1 + r).groupby(r.index.year).prod() - 1
    yearly = pd.DataFrame(yr)
    yearly.to_csv(os.path.join(out_dir, "bt_yearly.csv"), encoding="utf-8-sig")

    dl = pd.concat({k: v[["gross", "cost", "turnover", "n_hold", "invested"]] for k, v in daily.items()}, axis=1)
    dl = dl[dl.index >= "2013-01-01"]
    dl.columns = ["|".join(c) for c in dl.columns]
    dl.to_parquet(os.path.join(out_dir, "bt_daily.parquet"))

    # ---------------------------------------------------------------- 敏感度（S1：門檻 × 持有期，扣成本 Sharpe）
    sens = []
    for thr in (0.5, 1.0, 1.5, 2.0):
        for hold in (5, 10, 20, 40):
            tr = make_trades(inputs, (inputs.events["X"] >= thr).to_numpy(), 0, hold - 1, True)
            pf = portfolio(inputs, tr)
            for pn in ("IS", "OOS"):
                a, b = PERIODS[pn]
                m = (cal >= a) & (cal <= b)
                r = (pf["gross"] - pf["cost"]).to_numpy()[m]
                ex = r - rf_d[m]
                sens.append(dict(thr=thr, hold=hold, period=pn, sharpe_net=ex.mean() / ex.std() * np.sqrt(252),
                                 ann_ret_net=np.prod(1 + r) ** (252 / len(r)) - 1))
    sens = pd.DataFrame(sens)
    sens.to_csv(os.path.join(out_dir, "bt_sensitivity.csv"), index=False, encoding="utf-8-sig")
    plot_results(daily, sens, out_dir)
    return summ, yearly


def plot_results(daily, sens, out_dir):
    import matplotlib.pyplot as plt

    # Use the same rendering settings in the notebook and CLI.
    settings = dict(plt.rcParamsDefault)
    settings.pop("backend")
    settings.update({
        "font.sans-serif": ["Microsoft JhengHei", "Microsoft YaHei", "Noto Sans CJK TC", "Noto Sans CJK JP",
                            "SimHei", "Heiti TC", "Arial Unicode MS"],
        "axes.unicode_minus": False,
    })
    with plt.rc_context(settings), warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        show = [("S1_d1_X>=1|ew", "S1 營收驚喜（d1 進場）", "#1d4ed8"), ("S2_d6_X>=1|ew", "S2 d6 進場（統計窗口）", "#7c3aed"),
                ("S3_d6_X>=1_M>0|ew", "S3 驚喜＋法人同步買超", "#059669"), ("S4_d6_X>=1_M<=0|ew", "S4 驚喜、法人未同步", "#d97706"),
                ("benchmark|ew", "基準：股票池等權", "#6b7280")]
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
        for k, lab, col in show:
            pf = daily[k]
            r = (pf["gross"] - pf["cost"])
            r = r[r.index >= "2013-01-01"]
            eq = (1 + r).cumprod()
            ax1.plot(eq.index, eq, label=lab, color=col, lw=1.6 if k.startswith("S1") else 1.1)
            if k.startswith(("S1", "benchmark")):
                ax2.plot(eq.index, eq / eq.cummax() - 1, color=col, lw=1)
        for ax in (ax1, ax2):
            ax.axvline(pd.Timestamp("2021-01-01"), color="#dc2626", ls="--", lw=1)
        ax1.set_yscale("log")
        ax1.set_ylabel("淨值（扣成本，對數）")
        ax1.legend(fontsize=9, loc="upper left")
        ax1.set_title("營收驚喜策略權益曲線（等權、扣交易成本）；紅虛線左＝樣本內 2013–2020，右＝樣本外", fontsize=11)
        ax2.set_ylabel("回撤")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig_equity.png"), dpi=130)
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for ax, pn in zip(axes, ("IS", "OOS")):
            h = sens[sens["period"] == pn].pivot(index="thr", columns="hold", values="sharpe_net")
            im = ax.imshow(h.to_numpy(), cmap="RdYlGn", vmin=-1, vmax=2, aspect="auto")
            ax.set_xticks(range(h.shape[1]), h.columns)
            ax.set_yticks(range(h.shape[0]), [f"X ≥ {v}" for v in h.index])
            for (a, b), val in np.ndenumerate(h.to_numpy()):
                ax.text(b, a, f"{val:.2f}", ha="center", va="center", fontsize=10)
            ax.set_xlabel("持有交易日")
            ax.set_title(f"S1 扣成本 Sharpe｜{'樣本內 2013–2020' if pn == 'IS' else '樣本外 2021–'}", fontsize=11)
        fig.colorbar(im, ax=axes, shrink=0.8)
        fig.savefig(os.path.join(out_dir, "fig_bt_sensitivity.png"), dpi=130, bbox_inches="tight")
        plt.close(fig)


def format_summary(summ):
    cols = ["strategy", "period", "cost", "ann_ret", "ann_vol", "sharpe", "mdd", "alpha_ann", "alpha_t", "beta",
            "turnover_ann", "avg_hold", "invested", "win_rate", "avg_trade"]
    v = summ[(summ["weight"] == "ew") & (summ["period"] != "FULL")][cols].copy()
    for c in ("ann_ret", "ann_vol", "mdd", "alpha_ann", "invested", "win_rate", "avg_trade"):
        v[c] = (v[c] * 100).round(2)
    return v.round(2)


def main():
    import matplotlib

    matplotlib.use("Agg")
    warnings.filterwarnings("ignore")
    here = Path(__file__).resolve().parent
    data_dir = os.environ.get("NTUFC5_DATA", here.parent / "ntufc5_data")
    out_dir = here / "out"
    inputs = load_inputs(data_dir, out_dir)
    trades = build_trades(inputs, strategy_rules(inputs.events))
    portfolios = {name: portfolio(inputs, tr) for name, tr in trades.items()}
    daily = combine_portfolios(inputs, portfolios)
    summary, yearly = write_results(inputs, trades, daily, out_dir)

    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(format_summary(summary).to_string(index=False))
        print("\n每年報酬（扣成本、等權，%）")
        print((yearly * 100).round(1).to_string())
        print("done")


if __name__ == "__main__":
    main()
