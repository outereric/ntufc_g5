# Notebook guide

Use the [Section 7 backtest](#section-7-backtest) for the report's trading results.
Use the [original analysis](#original-analysis) for mediation and robustness tests.
The notebooks use different trading rules. In particular, S5 is long-only in
Section 7 and long-short in the original analysis.

## Setup

Run these commands from the repository root. The notebook requirements
include the packages used by the command-line runner.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-notebook.txt
```

In VS Code with the Jupyter extension, select the project's `.venv` kernel.
Use the [prepared inputs](../README.md#prepared-inputs) listed for your workflow.
Keep licensed inputs and new outputs local.

## Section 7 backtest

Complete the [setup](#setup) once before you run this notebook.

1. Put the three TEJ files in `data/parquet/`. To use a different folder,
   set `NTUFC5_RESEARCH_DATA` to the parent of `parquet/` before starting
   Jupyter, or set `DATA_ROOT` in the first code cell. Use the same snapshot
   for exact comparisons. This notebook runs independently of the original analysis.
2. Open [section7_backtest.ipynb](section7_backtest.ipynb), restart the
   kernel and choose **Run All**.
3. The last cell prints the new run folder under `data/local-runs/section7-*/`.
   Open its `v8/` folder for the four report tables. The six figures are
   in the run folder.

You can also run the notebook from the repository root with the environment
active. This command leaves the source notebook unchanged.

```sh
jupyter execute --timeout=300 notebooks/section7_backtest.ipynb
```

### Reading the results

Use 2013–2020 for strategy selection. Keep the rules fixed for the check
from 2021 through December 4, 2026. Both periods start in cash. The team
had already seen the later period during development, so independent
validation still requires fresh data.

| Report table | Comparison |
| --- | --- |
| 7-1 | S1 enters on day 1 with X ≥ 1. S2 waits until day 6. S3 and S4 split S2 by institutional co-buying over the first five sessions (M > 0 and M ≤ 0). All hold for 20 sessions. |
| 7-2 | Cross X thresholds of 1, 1.5 and 2 with holding periods of 20 and 40 sessions. S1 is the baseline. S5 uses X ≥ 2 and 40 sessions. |
| 7-3 | Compare S5 with two momentum filters. S6 requires positive momentum and S7 uses relative momentum. |
| 7-A | Compare calendar-year returns for S1, S5 and S6. The partial 2026 return is unannualized. |

S5 had the highest in-sample annualized return and Sharpe ratio in Table 7-2.
S6 had the highest in-sample Sharpe ratio and alpha in Table 7-3.
Holding periods can span later revenue announcements.

### Output files

| Path within the run folder | Contents |
| --- | --- |
| `v8/table_7_1.csv`, `v8/table_7_2.csv`, `v8/table_7_3.csv` | Report tables by period, including annualized alpha |
| `v8/table_7_A.csv` | Calendar-year returns for S1, S5 and S6 |
| `alpha_annual_pct.csv`, `calendar_returns_pct.csv` | Full-precision alpha and calendar-year returns in percent for the underlying comparisons |
| `table_7_1.csv`, `table_7_2.csv`, `table_7_3.csv` | Original wide numeric tables retained for exact comparisons with earlier runs |
| `metrics.csv`, `execution.csv`, `s1_liquidity.csv`, `momentum_intervals.csv` | Performance, execution, S1 liquidity and paired bootstrap intervals |
| `fig_7_*.png` | Six figures including the annual comparison. Labels fall back to English if no supported Chinese font is available. |

For each period, regress daily net strategy returns on the gross equal-weight
benchmark with an intercept. Annualized alpha is 252 times the daily intercept.
The risk-free rate is zero. This estimate adjusts for exposure to the benchmark
alone. The benchmark's own alpha is shown as a dash.

The notebook checks signal timing, sizing, repeated S1 and S5 results, the
regression intercepts and annual compounding. Keep data and executed outputs
local. Clear outputs before committing the source notebook.

## Original analysis

Use the [same environment](#setup) for the original notebook.
Open [ntufc5_mediation_colab.ipynb](ntufc5_mediation_colab.ipynb) locally
with all six input files under `data/`. Start in the repository root or
`notebooks/`. Restart the kernel and choose **Run All**. The first cell
refreshes input symlinks in `data/run/input/`. This notebook reuses
`data/run/out/` for results. Keep original files outside `data/run/`.

When rerunning mediation, start at cell 3.1 to reset the bootstrap seed.
Use the notebook's reference comparison to check the saved mediation values.
The notebook already contains saved outputs and reference values.
Install a supported Traditional Chinese font for readable figure labels.

The [local runner](../README.md#original-analysis) calls the same analysis
functions in `src/` and creates a separate folder for each run.
