# -*- coding: utf-8 -*-
"""把報告需要的數字集中印出（只讀 out/），方便核對。"""
import json
import os

import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 40)
j = json.load(open(os.path.join(OUT, "v2_results.json"), encoding="utf-8"))
print("HOLM", {k: (round(v["p"], 4), round(v["p_holm"], 4)) for k, v in j["holm"].items()})
print("POWER", {k: v for k, v in j["power"].items()})
print("BREAK", {k: (round(v["diff"], 4), round(v["t"], 2)) for k, v in j["breaks"].items()})
print("PERM", j["permutation"])
print("P5", {k: (round(v["ind"]["mean"], 4), round(v["ind"]["t"], 2)) for k, v in j["P5"].items()})
print("CHENYU", {k: (round(v["c"]["mean"], 3), round(v["c"]["t"], 2)) for k, v in j["chenyu"].items()})
print("DIAG", j["diag"])
cols = ["spec", "months", "avg_n", "c", "c_t", "a", "a_t", "b", "b_t", "ind", "ind_t", "prop", "prop_lo", "prop_hi", "boot_p"]
m = pd.read_csv(os.path.join(OUT, "v2_main.csv"))
print(m[cols].round(4).to_string(index=False))
md = pd.read_csv(os.path.join(OUT, "v2_M_definitions.csv"))
print(md[["M", "filter", "period", "date_fe", "a", "a_t", "b", "b_t", "ind", "ind_t", "prop", "prop_lo", "prop_hi"]].round(4).to_string(index=False))
d = pd.read_csv(os.path.join(OUT, "v2_designs.csv"))
print(d[["design", "period", "date_fe", "c", "c_t", "a", "a_t", "b", "b_t", "ind", "ind_t", "prop", "prop_lo", "prop_hi"]].round(4).to_string(index=False))
r = pd.read_csv(os.path.join(OUT, "v2_robustness.csv"))
print(r[["spec", "c", "c_t", "a", "a_t", "b", "b_t", "ind", "ind_t"]].round(4).to_string(index=False))
l = pd.read_csv(os.path.join(OUT, "v2c_L_more.csv"))
print(l[["spec", "period", "c", "c_t", "a", "a_t", "b", "b_t", "ind", "ind_t", "prop", "prop_lo", "prop_hi"]].round(4).to_string(index=False))
print(pd.read_csv(os.path.join(OUT, "v2c_misc.csv")))
s = pd.read_csv(os.path.join(OUT, "v2_single_factor.csv"))
print(s[s["size"] == "all"][["factor", "ret", "period", "IC", "ICIR", "IC_pos", "Q5_Q1", "Q5_Q1_t", "Q5_Q1_net", "Q5_long_net", "Q5_minus_all", "Q5_minus_all_t"]].round(3).to_string(index=False))
b = pd.read_csv(os.path.join(OUT, "v2_BH_indirect.csv"))
print("BH family size", len(b))
print(b[b["q_BH"] < 0.05][["spec", "ind", "t", "q_BH", "prop"]].round(4).to_string(index=False))
