# ntufc_g5

NTU FinTech group project: **Revenue Surprises and Institutional Co-Buying: Information Signal or Crowded Trade? Evidence from the Taiwan Stock Market.**

This project will test whether combining monthly revenue surprises and institutional co-buying provides a stronger signal than either one alone.

## Repository layout

- `data/`: Local TEJ data exports. Files in this folder are ignored by Git.
- `src/`: Reusable code for data preparation, signal construction, and backtesting.
- `notebooks/`: Exploratory analysis and result notebooks.

TEJ data and API credentials are not included.

## Run locally

Tested with Python 3.9 on macOS. Install the listed packages once. The runner
does not use a network connection, Google Drive, or Jupyter.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-local.txt
python src/run_local.py --smoke
```

The smoke test generates artificial inputs and runs the notebook's event panel
and calendar-time backtest. It checks event dates, the M calculation,
strategy coverage, costs and the equity figure. Its outputs are synthetic.

With authorized access to the group's prepared inputs, run:

```sh
python src/run_local.py --data-dir data
python src/run_local.py --data-dir data --full
```

Give `--data-dir` the directory directly above these two folders. The
runner uses the prepared schema. It starts after export and upstream cleaning.

| Folder | Required files |
| --- | --- |
| `parquet/` | `month_rev.parquet`, `insti_invest.parquet`, `adj_price.parquet` |
| `external/` | `book_equity_quarterly.csv`, `delist_classification.csv`, `riskfree_monthly.csv` |

Each run creates a new directory under ignored `data/local-runs/`. The first
command builds the event panel and backtest. Use `--full` to add the mediation,
robustness and event figures. Install a Traditional Chinese font recognized
by the notebook for readable figure labels. Find results and per-step logs
under the run's `out/` directory. The notebook and runner both copy
the shared helpers, event panel builder and backtest from `src/` into the
run directory. With `--full`, the runner extracts the remaining scripts
from their notebook cells. It stops on a failed step and skips the
interactive reference comparison. For an empirical rerun, compare the new
output with the team's approved reference locally.

Keep licensed inputs and generated empirical outputs local, including logs,
symlinks and event-level tables. Review the tracked notebook and Git history
before any public release. The notebook already contains saved outputs and
reference constants.
