#!/usr/bin/env python3
"""
trend_break_test.py -- When the groups were already moving apart before the
hikes (failed pre-trend), ask a narrower question: did the gap BREAK from its
own pre-existing trend after the hikes?

Model (yearly, FY2019, FY2020, FY2022-FY2025; FY2021 COVID left out):
    Y_it = a_i + g_t + b1 Treat x During + b2 Treat x Sustained
           + c (Treat x (fy - 2022)) + FY2022 controls x period + e
c = the treated group's own linear trend; b1, b2 = the break from it.

Usage: python trend_break_test.py --data panel_annual.csv --split debt_avg --out trend_break_debt_avg.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import yearly_h1_h2 as Y  # noqa: E402
from fe_tools import cell, fit  # noqa: E402

KEYS = ["leverage", "tl_ta", "debt_ol", "ln_debt", "ln_ta", "int_op",
        "cov_lt15", "int_debt", "int_sales"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", choices=["size", "debt", "debt_avg"], default="size")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    Y.set_split(a.split)
    d = Y.build(a.data, a.split)
    d = d[d.fy != 2021].copy()
    d["s_trend"] = d.small * (d.fy - 2022)
    xc = Y.ctrl(Y.CONTROLS)
    md = [f"**Break from trend: {Y.T_LAB} vs {Y.C_LAB} ({a.split} split), "
          "FY2019-20 + FY2022-25**", "",
          f"| Outcome | {Y.T_LAB} own trend / year | Break: During | Break: Sustained | Obs (firms) |",
          "|---|---:|---:|---:|---:|"]
    for v in KEYS:
        if v == "int_debt":
            sub = d[d.fy >= 2020]                 # needs last year's debt
        else:
            sub = d
        m, _ = fit(sub, v, ["s_during", "s_sust", "s_trend"], extra=xc)
        md.append(f"| {Y.LAB[v]} | {cell(m, 's_trend')} | {cell(m, 's_during')} | "
                  f"{cell(m, 's_sust')} | {m.nobs} ({m.G}) |")
    md += ["", "*Notes:* Firm + year FE, FY2022 controls x period, firm-clustered "
           "SE. A significant break = the gap changed after the hikes beyond the "
           "path it was already on. \\* p<0.10, \\*\\* p<0.05, \\*\\*\\* p<0.01."]
    Path(a.out).write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
