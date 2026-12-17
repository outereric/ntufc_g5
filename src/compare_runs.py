"""Compare the output files from two local pipeline runs."""
import argparse
from filecmp import cmp
from pathlib import Path


def output_files(run):
    out = run / "out"
    if not out.is_dir():
        raise ValueError(f"Run directory has no out/ folder: {run}")

    files = set()
    for path in out.rglob("*"):
        relative = path.relative_to(out)
        if path.is_file() and (path.suffix != ".log" or relative == Path("summarize_final.log")):
            files.add(relative)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Baseline run directory containing out/")
    parser.add_argument("candidate", type=Path, help="Candidate run directory containing out/")
    args = parser.parse_args()

    try:
        baseline = output_files(args.baseline)
        candidate = output_files(args.candidate)
        if not baseline and not candidate:
            raise ValueError("Both run directories lack comparable outputs.")
        shared = baseline & candidate
        changed = {
            name for name in shared
            if not cmp(args.baseline / "out" / name, args.candidate / "out" / name, shallow=False)
        }
    except (OSError, ValueError) as error:
        parser.error(str(error))

    missing = baseline - candidate
    extra = candidate - baseline
    for label, files in (
        ("Missing from candidate", missing),
        ("Only in candidate", extra),
        ("Changed", changed),
    ):
        for name in sorted(files):
            print(f"{label}: {name.as_posix()}")
    print(f"{len(shared) - len(changed)} matched, {len(changed)} changed, "
          f"{len(missing)} missing, {len(extra)} extra.")
    return int(bool(changed or missing or extra))


if __name__ == "__main__":
    raise SystemExit(main())
