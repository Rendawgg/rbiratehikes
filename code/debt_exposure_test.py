#!/usr/bin/env python3
"""
debt_exposure_test.py -- Is it SIZE or DEBT EXPOSURE that decides who feels
the rate hikes?  Splits firms by FY2022 leverage (debt / assets, above vs
below the sample median) and runs the same DiD as the main analysis, plus a
version with both splits together (Small x period and HighDebt x period).

Yearly (FY2022-25, firm + year FE) and quarterly (FY2022 Q1 - FY2025 Q4,
firm + quarter FE).  Controls: FY2022 investment rate, cash flow / assets and
operating margin ranks x period (leverage left out: it now defines the group).

Usage: python debt_exposure_test.py --annual panel_annual.csv --quarterly panel_quarterly.csv --out debt_exposure_output
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import quarterly_h2 as Q  # noqa: E402
import yearly_h1_h2 as Y  # noqa: E402
from fe_tools import cell, fit  # noqa: E402

OUT = [("int_op", "Interest / operating profit"),
       ("cov_lt15", "Coverage < 1.5x (share of borrowers)"),
       ("int_debt", "Interest / debt (cost of debt)"),
       ("int_sales", "Interest / sales")]
CTRL = ["invest_rate", "cash_flow", "op_margin"]


def add_groups(d, hi):
    d = d.copy()
    d["hidebt"] = d.firm.map(hi).astype(float)
    d = d[d.hidebt.notna()].copy()
    d["h_during"] = d.hidebt * d.during
    d["h_sust"] = d.hidebt * d.sust
    return d


def run(d, fe, label):
    xc = Y.ctrl(CTRL)
    rows = []
    for v, lab in OUT:
        m1, _ = fit(d, v, ["h_during", "h_sust"], extra=xc, fe=fe)
        m2, _ = fit(d, v, ["h_during", "h_sust", "s_during", "s_sust"],
                    extra=xc, fe=fe)
        rows.append(dict(freq=label, outcome=lab,
                         high_debt_during=cell(m1, "h_during"),
                         high_debt_sust=cell(m1, "h_sust"),
                         both_high_debt_during=cell(m2, "h_during"),
                         both_small_during=cell(m2, "s_during"),
                         both_high_debt_sust=cell(m2, "h_sust"),
                         both_small_sust=cell(m2, "s_sust"),
                         nobs=m1.nobs, firms=m1.G,
                         _hd=m1.params["h_during"], _hs=m1.params["h_sust"],
                         _hdp=m1.pvalues["h_during"], _hsp=m1.pvalues["h_sust"],
                         _sd=m2.params["s_during"], _sdp=m2.pvalues["s_during"],
                         _hd2=m2.params["h_during"], _hd2p=m2.pvalues["h_during"]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annual", required=True)
    ap.add_argument("--quarterly", required=True)
    ap.add_argument("--out", default="debt_exposure_output")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    ann = Y.build(a.annual)
    lev22 = ann[ann.fy == 2022].set_index("firm").leverage
    hi = (lev22 > lev22.median()).astype(int)
    f22 = ann[ann.fy == 2022].assign(hidebt=lambda x: x.firm.map(hi))
    xt = pd.crosstab(f22.group, f22.hidebt.map({0: "Low debt", 1: "High debt"}))
    print("FY2022 groups (rows = size, cols = debt):\n", xt)
    print(f"Median FY2022 leverage = {lev22.median():.3f}")
    print(f22.groupby('hidebt').leverage.median().rename('median leverage'))

    yest = add_groups(ann[ann.fy.between(2022, 2025)], hi)
    rows = run(yest, ("firm", "t"), "Yearly")
    q = Q.build_q(Q.load_quarterly(a.quarterly), ann)
    qest = add_groups(q[q.fy.between(2022, 2025)], hi)
    rows += run(qest, ("firm", "t"), "Quarterly")
    res = pd.DataFrame(rows)
    res.to_csv(out / "debt_exposure_results.csv", index=False)

    md = ["**Debt exposure vs size: High-debt (FY2022 leverage above median) "
          "x period, alone and together with Small x period**", "",
          "| Freq | Outcome | High debt x During | High debt x Sustained | "
          "Both in: High debt x During | Both in: Small x During | Obs (firms) |",
          "|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        md.append(f"| {r['freq']} | {r['outcome']} | {r['high_debt_during']} | "
                  f"{r['high_debt_sust']} | {r['both_high_debt_during']} | "
                  f"{r['both_small_during']} | {r['nobs']} ({r['firms']}) |")
    md += ["", "*Notes:* Base FY2022. Firm + year (or quarter) FE; controls = "
           "FY2022 ranks of investment rate, cash flow/assets, operating margin "
           "x period. Firm-clustered SE. \\* p<0.10, \\*\\* p<0.05, \\*\\*\\* p<0.01."]
    (out / "table_debt_exposure.md").write_text("\n".join(md))
    print("\n".join(md))

    # medians by debt group for the chart
    med = []
    for lab, d, tcol in [("Yearly", ann.assign(hidebt=ann.firm.map(hi)), "fy")]:
        g = d[d.fy.between(2019, 2025)].groupby(["hidebt", "fy"]).int_op.median()
        med.append(g.rename("int_op_median").reset_index())
    pd.concat(med).to_csv(out / "int_op_median_by_debt_group.csv", index=False)
    qg = qest.groupby(["hidebt", "fy", "fq"]).int_op.median().rename(
        "int_op_median").reset_index()
    qg.to_csv(out / "q_int_op_median_by_debt_group.csv", index=False)


if __name__ == "__main__":
    main()
