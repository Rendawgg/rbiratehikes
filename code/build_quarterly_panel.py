#!/usr/bin/env python3
"""
build_quarterly_panel.py -- turn the NSE XBRL quarterly-results scrape into
panel_quarterly.csv for quarterly_h2.py.

Source: NSE corporate filings, financial results (quarterly), XBRL files.
Consolidated figures where a firm files them (same basis as panel_annual.csv),
else standalone.  Values converted from rupees to Rs crore.

Raw input (nse_xbrl_raw.csv, one row per filing):
    symbol, quarter_end, consolidated, nature,
    q_<tag>  = value for the quarter (XBRL context OneD)
    y_<tag>  = value for the year-to-date (context FourD)

Definitions (same as Screener / panel_annual.csv):
    sales            = RevenueFromOperations
    interest         = FinanceCosts
    depreciation     = DepreciationDepletionAndAmortisationExpense
    operating_profit = sales - (Expenses - FinanceCosts - Depreciation)
                       (i.e. before other income, interest, depreciation, tax)
    net_profit       = ProfitLossForPeriod

Filling gaps WITHOUT inventing numbers (column `source` records which rule):
    filing        the quarter's own filing
    ytd_diff      quarter = year-to-date(this quarter) - year-to-date(previous
                  quarter), both from the firms' own filings
    annual_minus_9m   Q4 = annual figure (panel_annual.csv) - Apr-Dec
                  year-to-date from the Q3 filing.  Used for Q4 FY2025, which
                  is missing from the NSE listing, and any other missing Q4.
Nothing is interpolated or spread evenly; a quarter that cannot be built
from reported numbers stays missing.

Usage: python build_quarterly_panel.py --raw nse_xbrl_raw.csv --annual panel_annual.csv --out panel_quarterly.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

VARS = ["sales", "expenses", "interest", "depreciation", "net_profit",
        "other_income", "pbt"]
TAGMAP = {"RevenueFromOperations": "sales", "Expenses": "expenses",
          "FinanceCosts": "interest",
          "DepreciationDepletionAndAmortisationExpense": "depreciation",
          "ProfitLossForPeriod": "net_profit", "OtherIncome": "other_income",
          "ProfitBeforeTax": "pbt"}


def fiscal(d):
    fy = np.where(d.dt.month <= 3, d.dt.year, d.dt.year + 1)
    fq = d.dt.month.map({6: 1, 9: 2, 12: 3, 3: 4})
    return fy, fq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--annual", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    raw = pd.read_csv(a.raw)
    raw["quarter_end"] = pd.to_datetime(raw.quarter_end)
    raw["fy"], raw["fq"] = fiscal(raw.quarter_end)
    for p in ("q", "y"):
        for tag, v in TAGMAP.items():
            col = f"{p}_{tag}"
            raw[f"{p}_{v}"] = pd.to_numeric(raw.get(col), errors="coerce") / 1e7
    raw = raw.rename(columns={"symbol": "firm"})

    # full grid of firm x quarter (FY2019 Q1 .. FY2025 Q4)
    firms = raw.firm.unique()
    grid = pd.MultiIndex.from_product([firms, range(2019, 2026), range(1, 5)],
                                      names=["firm", "fy", "fq"]).to_frame(index=False)
    d = grid.merge(raw, on=["firm", "fy", "fq"], how="left")
    d = d.sort_values(["firm", "fy", "fq"]).reset_index(drop=True)
    d["source"] = np.where(d.q_sales.notna(), "filing", "")
    for v in VARS:
        d[v] = d[f"q_{v}"]

    # Q1 YTD = Q1 itself
    for v in VARS:
        d.loc[(d.fq == 1) & d[f"y_{v}"].isna(), f"y_{v}"] = d[f"q_{v}"]

    # a missing quarter's YTD = next quarter's YTD - next quarter's own value
    for _ in range(3):
        for v in VARS:
            g = d.groupby(["firm", "fy"])
            nxt = g[f"y_{v}"].shift(-1) - g[f"q_{v}"].shift(-1)
            m = d[f"y_{v}"].isna() & nxt.notna()
            d.loc[m, f"y_{v}"] = nxt[m]
    # Q1: its value equals its YTD
    for v in VARS:
        m = (d.fq == 1) & d[f"q_{v}"].isna() & d[f"y_{v}"].notna()
        d.loc[m, v] = d.loc[m, f"y_{v}"]
    # rule 2: quarter = YTD(k) - YTD(k-1), same firm and fiscal year
    for v in VARS:
        prev = d.groupby(["firm", "fy"])[f"y_{v}"].shift(1)
        fill = d[f"y_{v}"] - prev
        m = d[v].isna() & fill.notna() & (d.fq > 1)
        d.loc[m, v] = fill[m]
    d.loc[(d.source == "") & d.sales.notna(), "source"] = "ytd_diff"

    # rule 3: missing Q4 = annual - 9M YTD from the Q3 filing
    ann = pd.read_csv(a.annual)[["firm", "fy", "sales", "interest",
                                 "depreciation", "net_profit", "expenses",
                                 "other_income", "profit_before_tax"]]
    ann = ann.rename(columns={"profit_before_tax": "pbt"})
    y3 = d[d.fq == 3][["firm", "fy"] + [f"y_{v}" for v in VARS]]
    q4 = ann.merge(y3, on=["firm", "fy"], how="inner")
    q4["fq"] = 4
    # Screener's annual "expenses" exclude interest and depreciation; XBRL
    # "Expenses" include them -> rebuild a comparable annual total.
    q4["expenses_x"] = q4.expenses + q4.interest + q4.depreciation
    for v in VARS:
        src = "expenses_x" if v == "expenses" else v
        q4[f"a4_{v}"] = q4[src] - q4[f"y_{v}"]
    d = d.merge(q4[["firm", "fy", "fq"] + [f"a4_{v}" for v in VARS]],
                on=["firm", "fy", "fq"], how="left")
    m4 = d.sales.isna() & d.a4_sales.notna()
    for v in VARS:
        d.loc[m4, v] = d.loc[m4, f"a4_{v}"]
    d.loc[m4, "source"] = "annual_minus_9m"

    d["operating_profit"] = d.sales - (d.expenses - d.interest - d.depreciation)
    qe = {1: "06-30", 2: "09-30", 3: "12-31", 4: "03-31"}
    d["quarter_end"] = [f"{fy - 1 if fq < 4 else fy}-{qe[fq]}"
                        for fy, fq in zip(d.fy, d.fq)]
    out = d[d.sales.notna()][["firm", "quarter_end", "fy", "fq", "sales",
                              "operating_profit", "interest", "depreciation",
                              "net_profit", "other_income", "source"]]
    out = out.round(2)
    out.to_csv(a.out, index=False)
    print(f"Quarterly panel: {len(out)} firm-quarters, {out.firm.nunique()} "
          f"firms -> {a.out}")
    print(out.source.value_counts().to_string())
    print(out.groupby("fy").firm.nunique().rename("firms per FY").to_string())


if __name__ == "__main__":
    main()
