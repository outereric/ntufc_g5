"""Run the analysis and backtest scripts from local inputs."""
import argparse
import os
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
INPUT_FILES = (
    "parquet/month_rev.parquet",
    "parquet/insti_invest.parquet",
    "parquet/adj_price.parquet",
    "external/book_equity_quarterly.csv",
    "external/delist_classification.csv",
    "external/riskfree_monthly.csv",
)
ANALYSIS = (
    "build_pre_extra.py",
    "analyze_v2.py",
    "analyze_v2c.py",
    "summarize_final.py",
    "event_plots_v2.py",
    "figures_v2.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data-dir", type=Path, help="Directory with parquet/ and external/")
    source.add_argument("--smoke", action="store_true", help="Run panel and backtest on synthetic data")
    parser.add_argument("--full", action="store_true", help="Also run mediation, robustness and figures")
    args = parser.parse_args()
    if args.smoke and args.full:
        parser.error("--smoke supports panel and backtest only")

    if args.data_dir:
        data_dir = args.data_dir.resolve()
        missing = [name for name in INPUT_FILES if not (data_dir / name).exists()]
        if missing:
            parser.error("Missing local inputs: " + ", ".join(missing))

    runs = ROOT / "data" / "local-runs"
    runs.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="synthetic-" if args.smoke else "licensed-", dir=runs))
    out = work / "out"
    out.mkdir()
    print(f"Run directory: {work}", flush=True)
    if args.smoke:
        sys.path.insert(0, str(ROOT / "tests"))
        from synthetic_inputs import make_inputs, check_outputs

        data_dir = work / "synthetic"
        make_inputs(data_dir)

    inputs = work / "input"
    inputs.mkdir()
    for name in INPUT_FILES:
        (inputs / Path(name).name).symlink_to(data_dir / name)

    steps = ["build_panel_v2.py"]
    if args.full:
        steps.extend(ANALYSIS)
    steps.append("backtest.py")
    for name in ("medlib.py", *steps):
        copyfile(ROOT / "src" / name, work / name)
    env = dict(os.environ, NTUFC5_DATA=str(inputs))
    env.setdefault("MPLCONFIGDIR", str(work / "matplotlib"))
    for name in steps:
        log_path = out / f"{Path(name).stem}.log"
        print(f"Running {name}", flush=True)
        with log_path.open("w", encoding="utf-8") as log:
            result = subprocess.run(
                [sys.executable, "-X", "utf8", name], cwd=work, env=env,
                stdout=log, stderr=subprocess.STDOUT,
            )
        if result.returncode:
            sys.exit(f"{name} exited with status {result.returncode}. See {log_path}")

    if args.smoke:
        check_outputs(out)
        print("Synthetic checks passed")
    print(f"Outputs: {out}")


if __name__ == "__main__":
    main()
