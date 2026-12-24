"""Deterministic artificial inputs and checks for run_local.py --smoke."""
import numpy as np
import pandas as pd


def make_inputs(root):
    parquet = root / "parquet"
    external = root / "external"
    parquet.mkdir(parents=True)
    external.mkdir()
    rng = np.random.default_rng(73)
    dates = pd.bdate_range("2011-01-03", "2022-04-29")
    months = pd.period_range("2012-01", "2022-02", freq="M")
    prices, flows, revenue = [], [], []
    codes = [str(n) for n in range(9900, 9912)]

    for i, code in enumerate(codes):
        close = 100 * np.exp(rng.normal(0, 0.009, len(dates)).cumsum())
        daily = {"公司簡稱": code, "年月日": dates.strftime("%Y%m%d")}
        prices.append(pd.DataFrame({
            **daily,
            "開盤價(元)": close * np.exp(rng.normal(0, 0.002, len(dates))),
            "收盤價(元)": close, "成交量(千股)": 500.0, "市值(百萬元)": 1000.0,
            "流通在外股數(千股)": 10000.0, "市場別": "TSE",
            "TSE 產業別": "24", "漲跌停": "",
        }))
        flow = rng.integers(-50, 51, size=(3, len(dates)))
        yoy = rng.normal(0, 3, len(months))
        announcements = months.to_timestamp(how="end").normalize() + pd.Timedelta(days=8)
        for m in range(i % 3 + 12, len(months), 3):
            yoy[m] += 25
            d1 = dates.searchsorted(announcements[m], side="right")
            flow[:, d1:d1 + 5] += 130 if i % 2 == 0 else -130
        flows.append(pd.DataFrame({
            **daily, "外資買賣超(張)": flow[0], "投信買賣超(張)": flow[1],
            "自營買賣超(張)": flow[2],
        }))
        revenue.append(pd.DataFrame({
            "公司簡稱": code, "年月": months.strftime("%Y%m"),
            "營收發布日": announcements.strftime("%Y%m%d").astype(int),
            "單月營收成長率％": yoy, "去年單月營收(千元)": 1000.0, "TSE 產業別": "24",
        }))

    for name, tables in (("adj_price", prices), ("insti_invest", flows), ("month_rev", revenue)):
        pd.concat(tables, ignore_index=True).to_parquet(parquet / f"{name}.parquet", index=False)
    pd.DataFrame({
        "id": codes, "avail_date": "2012-12-31", "equity_parent": 500000,
    }).to_csv(external / "book_equity_quarterly.csv", index=False)
    pd.DataFrame({
        "id": [codes[-1]], "delist_date": ["20220502"], "label": ["other"],
    }).to_csv(external / "delist_classification.csv", index=False)
    pd.DataFrame({
        "ym": pd.period_range("2011-01", "2022-04", freq="M").astype(str),
        "rf_monthly": 0.0002,
    }).to_csv(external / "riskfree_monthly.csv", index=False)


def check_outputs(out):
    events = pd.read_parquet(out / "events_v2.parquet")
    assert (events["d1"] > events["A"]).all()
    assert np.allclose(
        events["Mmin_post"], events[["z5_F", "z5_T", "z5_D"]].min(axis=1, skipna=False),
        equal_nan=True,
    )
    summary = pd.read_csv(out / "bt_summary.csv")
    rows = summary.query("period == 'FULL' and cost == 'net'").set_index("strategy")
    names = ["S1_d1_X>=1", "S2_d6_X>=1", "S3_d6_X>=1_M>0", "S4_d6_X>=1_M<=0"]
    assert (rows.loc[names, "n_trades"] > 0).all()
    assert rows.loc[names[1], "n_trades"] == rows.loc[names[2:], "n_trades"].sum()
    daily = pd.read_parquet(out / "bt_daily.parquet")
    assert np.isfinite(daily["S1_d1_X>=1|ew|gross"]).all()
    assert (daily["S1_d1_X>=1|ew|cost"].abs() > 0).any()
    assert (out / "fig_equity.png").stat().st_size > 0
