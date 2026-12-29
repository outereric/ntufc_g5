# ntufc_g5

NTU FinTech group project: **Revenue Surprises and Institutional Co-Buying: Information Signal or Crowded Trade? Evidence from the Taiwan Stock Market.**

This project will test whether combining monthly revenue surprises and institutional co-buying provides a stronger signal than either one alone.

## Repository layout

- `data/`: Local TEJ data exports. Files in this folder are ignored by Git.
- `src/`: Reusable code for data preparation, signal construction, and backtesting.
- `notebooks/`: Exploratory analysis and result notebooks.

TEJ data and API credentials are not included.

## Reproduce Section 7

Open [the Section 7 notebook](notebooks/section7_backtest.ipynb) in VS Code
with the Jupyter extension. This is the report's long-only analysis. The
original analysis below uses different trading rules and strategy names.

1. From the project root, create and activate the Python environment once.

   ```sh
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements-notebook.txt
   ```

2. Put the three prepared TEJ files in `data/parquet/` or set
   `NTUFC5_RESEARCH_DATA` to the parent of your `parquet/` directory.
   The required files are `month_rev.parquet`, `insti_invest.parquet` and
   `adj_price.parquet`. The notebook reads these directly. It needs no
   external CSVs, Drive connection, or prior analysis outputs.
3. Select the project's `.venv` kernel, restart it and choose **Run All**.
   The first code cell holds the shared settings. Each full run writes
   three report tables, the full metrics, execution checks, S1 liquidity
   counts, bootstrap intervals and five PNG figures to a new ignored
   `data/local-runs/section7-*/` folder. The final cell prints its path.
   Plot labels switch to English when no supported Chinese font is available.

For a terminal run, activate the same environment and run this command
from the project root. It leaves the source notebook unexecuted.

```sh
jupyter execute --timeout=300 notebooks/section7_backtest.ipynb
```

Use the same prepared data snapshot for comparisons. The two periods each
start in cash. The later period has been reviewed before. The notebook
checks signal timing, daily sizing, and the repeated S1 and S5 baselines.
Keep the executed notebook and outputs local. Clear all outputs before
committing the source notebook.

## Run the original analysis locally

Tested with Python 3.9 on macOS. Install the listed packages once. The runner
does not use a network connection, Google Drive, or Jupyter.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-local.txt
python src/run_local.py --smoke
```

The smoke test generates artificial inputs and runs the event panel builder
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
under the run's `out/` directory. The notebook shows each main mediation
stage and each backtest step in separate cells. Both it and the CLI call
the same analysis functions in `src/`. Start at notebook cell 3.1 when
rerunning the mediation cells so the bootstrap starts from its initial
seed. Use the notebook's reference comparison to check the team's saved
mediation values locally. The runner stops on a failed step.

Keep licensed inputs and generated empirical outputs local, including logs,
symlinks and event-level tables. Review the tracked notebook and Git history
before any public release. The notebook already contains saved outputs and
reference constants.

## Compare two runs

Pass the directories of two completed runs, each containing `out/`.

```sh
python src/compare_runs.py data/local-runs/BASELINE data/local-runs/CANDIDATE
```

The command compares output files byte for byte and prints file names and
counts. It includes `summarize_final.log` as a report and skips the other
step logs. Exit status 0 means the outputs match, 1 means a file differs or
exists in only one run, and 2 means the arguments or run directories are invalid.
