# ntufc_g5

**Revenue Surprises and Institutional Co-Buying: Information Signal or Crowded Trade? Evidence from the Taiwan Stock Market.**

This is **Group Five’s** final project for the **NTU FinTech Club**.

We test whether monthly revenue surprises predict
stock returns in Taiwan and whether institutional co-buying helps explain
those returns.

## Start here

| Goal | Entry point |
| --- | --- |
| Reproduce Section 7 of the report (v8) | [Long-only backtest](notebooks/section7_backtest.ipynb) · [Setup, tables and figures](notebooks/README.md#section-7-backtest) |
| Run the original mediation, robustness and trading analysis | [Original notebook](notebooks/ntufc5_mediation_colab.ipynb) · [Notebook guide](notebooks/README.md#original-analysis) · [Command line](#original-analysis) |
| Check the pipeline without TEJ data | [Synthetic smoke test](#synthetic-smoke-test) |
| Build the slides | Compile [the presentation](presentation/QT5_final_presentation.tex) twice with XeLaTeX and Noto Sans CJK TC. |

The two notebooks use different trading rules and strategy labels.
Use the Section 7 notebook for Tables 7-1 to 7-3, Appendix Table 7-A and all six figures.

## Repository layout

| Path | Contents |
| --- | --- |
| [notebooks/](notebooks/) | Both notebooks and their [run instructions](notebooks/README.md) |
| [src/](src/) | Panel construction, mediation, backtests, plots and command-line tools |
| [tests/](tests/) | Synthetic inputs for the smoke test |
| [presentation/](presentation/) | LaTeX source for the final slides |
| [data/](data/) | Local inputs and generated runs, ignored by Git |
| [requirements-local.txt](requirements-local.txt) · [requirements-notebook.txt](requirements-notebook.txt) | Python packages for the command line and notebooks, respectively |

## Synthetic smoke test

Run from the repository root. Tested with Python 3.9 on macOS.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-local.txt
python src/run_local.py --smoke
```

The test builds a synthetic event panel and runs the original backtest.
It checks event dates, the co-buying measure M, strategy coverage, costs
and the equity figure. It does not reproduce the empirical results.

## Prepared inputs

TEJ data and credentials are excluded. Both workflows start after export
and upstream cleaning. Keep licensed inputs, links, logs and generated
results local.

| Default folder | Required files | Used by |
| --- | --- | --- |
| `data/parquet/` | `month_rev.parquet`, `insti_invest.parquet`, `adj_price.parquet` | Both workflows |
| `data/external/` | `book_equity_quarterly.csv`, `delist_classification.csv`, `riskfree_monthly.csv` | Original analysis only |

## Original analysis

With the environment above active, pass the parent of `parquet/` and
`external/` to the [runner](src/run_local.py). Choose one command.

```sh
# Event panel and original backtest
python src/run_local.py --data-dir data

# Also include mediation, robustness tests and event figures
python src/run_local.py --data-dir data --full
```

Each run creates a folder under `data/local-runs/` with results and step
logs in `out/`. The runner stops on a failed step. It works offline without
Jupyter or Google Drive.

### Compare two original runs

Replace `BASELINE` and `CANDIDATE` with two run folders that contain `out/`.

```sh
python src/compare_runs.py data/local-runs/BASELINE data/local-runs/CANDIDATE
```

The [comparison tool](src/compare_runs.py) checks files byte for byte.
It includes `summarize_final.log` and skips other step logs. Exit code 0
means the outputs match, 1 means a file differs or is missing, and 2
means the arguments or run directories are invalid.
