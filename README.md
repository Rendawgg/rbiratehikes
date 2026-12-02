# RBI tightening and small vs large firms: H1 (yearly) and H2 (yearly + quarterly)
Names: Maan, Renaya
## Files
- `fe_tools.py`: shared regression code (firm/time fixed effects, firm-clustered SE)
- `yearly_h1_h2.py`: yearly tests of H1 and H2 → `yearly_output/`
- `quarterly_h2.py`: quarterly test of H2 plus a yearly vs quarterly comparison → `quarterly_output/`
- `panel_quarterly_TEMPLATE.csv`: blank sheet to fill (349 firms × 28 quarters, Q1 FY19–Q4 FY25)

Needs pandas, numpy, scipy and matplotlib. Keep all three .py files in one folder.

## Design (same years as the EDA / preliminary-analysis doc)
- **Size groups:** Small vs Large, split at the FY2022 total-assets median (174 vs 175 firms). Robustness check: bottom third vs top third.
- **Periods:**
  - Pre = FY2022 (base)
  - During = FY2023–24
  - Sustained = FY2025
  - FY2019–20 are used only as the pre-COVID check in the event study. FY2021 (COVID) is never in the main regression.
- **Controls:** FY2022 percentile rank of leverage, investment rate, cash flow / assets and operating margin, each × During and × Sustained.
- **Fixed effects:** firm + year (yearly) or firm + quarter (quarterly).
- **Standard errors:** clustered by firm.
- **Outliers:** no winsorizing. For outcomes with extreme values, there is also an outlier-proof median check (`table_median_changes.md`).

## Run
```
python yearly_h1_h2.py --data panel_annual.csv --out yearly_output
python quarterly_h2.py --annual panel_annual.csv --quarterly panel_quarterly.csv --out quarterly_output
python quarterly_h2.py --annual panel_annual.csv --selftest --out selftest_output   # pipeline check on synthetic data
```

## Quarterly data to collect (fill the template)
- **Required columns:** `firm` (NSE symbol), `quarter_end`, `sales`, `operating_profit`, `interest`.
- **Optional columns:** `depreciation`, `net_profit`, `borrowings`.
  - Borrowings are reported only every half-year. Leave other quarters blank, and the script carries the last value forward.
  - If you have no borrowings at all, the script uses debt at the end of the previous fiscal year.
- **Sources:** CMIE Prowess (quarterly results), or BSE/NSE quarterly result filings.
- **Units:** use standalone or consolidated figures, whichever panel_annual.csv uses, in Rs crore.
- **Check:** the script tests whether the 4 quarters add up to the annual figures (`reconciliation_quarters_vs_annual.csv`). A high mismatch share means the quarterly source doesn't match the annual one.

## Outputs
- `tables/table_H1_main.md`, `table_H2_main.md`: main DiD results
- `*_robustness.md`: no controls, + COVID exposure, sector × year FE, terciles, borrowers only
- `table_median_changes.md`: outlier-proof Small vs Large comparison
- `table_medians_by_period.md`: descriptive medians
- `event_study_coefs.csv`: event-study estimates and pre-COVID test p-values
- Quarterly only:
  - `table_H2_quarterly.md`
  - `table_H2_yearly_vs_quarterly.md`
  - `table_H2_repo_lags.md`
- `figures/`: trends and event studies. Grey bands mark COVID, During and Sustained.

## Quarterly data: how it was collected (29 Nov 2026)
- **Source:** NSE corporate filings → Financial Results (Quarterly), read from the companies' own XBRL filings on nsearchives.nseindia.in with Claude in Chrome.
  - Raw scrape: `data/nse_quarterly_xbrl_raw.csv` (7,126 filings, 335 of 349 firms).
  - The 14 firms with no NSE filings are mostly recently listed companies and REITs.
- **Basis:** consolidated results where the firm files them (the same basis as panel_annual.csv), else standalone. Converted to Rs crore.
- **Builder:** `code/build_quarterly_panel.py` → `data/panel_quarterly.csv` (7,771 firm-quarters).
  - Operating profit is computed as sales − (expenses − interest − depreciation), the same as Screener.
- **Gap filling.** The `source` column says which rule was used. Nothing is spread evenly or interpolated:
  - `filing`: the quarter's own filing (7,126 rows)
  - `ytd_diff`: built from year-to-date figures in the firm's own filings (266 rows)
  - `annual_minus_9m`: Q4 = annual figure − April–December figure from the Q3 filing (379 rows). This is mainly Q4 FY2025, which NSE's listing does not include.
- **Known gaps:** about 200 XBRL files from 2018–19 returned "not found" on NSE, so FY2019 coverage is thin (167 firms). This only affects the pre-COVID check.
- **Check:** the four quarters add up to the annual figure within 5% for 93% of firm-years for sales, 90% for operating profit and 79% for interest. See `quarterly_output/tables/reconciliation_quarters_vs_annual.csv`.

## Debt split: the second face (30 Nov 2026)
The same pipeline runs with firms split by debt instead of size: add `--split debt_avg` (main) or `--split debt` (check) to `yearly_h1_h2.py` and `quarterly_h2.py`.
- `debt_avg` (main): High debt = average debt/assets over FY2019–21 above the median (171 High vs 178 Low). Leverage is dropped from the controls.
- `debt` (check): High debt = FY2022 debt/assets above the median (17.3%). This version picks up some firms whose debt was only temporarily high in FY2022, so their later drop is partly a return to normal. Do not use it as the main result.
- `code/trend_break_test.py`: high-debt firms were already cutting debt before the hikes, so the "before" trends don't match. This test adds each group's own yearly trend (FY2019–20 and FY2022–25) and asks whether the gap broke from that trend after the hikes.
- Outputs are in `debt_split/`:
  - `yearly_output_debt_avg/`, `quarterly_output_debt_avg/`: main debt-split results
  - `*_debt_fy22/`: the FY2022-based check
  - `trend_break_*.md`: break-from-trend results for the debt and size splits
