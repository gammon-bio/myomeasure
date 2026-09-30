"""aggregate.py — combine per-batch measurements into the run-level outputs.

Runs inside the ``cellpose`` conda env (via ``conda run``) because it needs pandas.
It concatenates every batch's ``measurements.csv`` and recomputes ``group_summary.csv``
REPLICATING run_inference.py exactly:

    valid   = combined[combined["mean_diameter"] > 0]
    summary = valid.groupby("group")["mean_diameter"].agg(
                  ["count", "mean", "median", "std", "min", "max"]).round(2)

The agg column order (count, mean, median, std, min, max) and the NaN std for single-row
groups are intentional — they match the reference pipeline so numbers don't drift.

Usage:
    python aggregate.py <batch1.csv> [<batch2.csv> ...] \
        --out-csv <combined.csv> --out-summary <group_summary.csv>
"""

import argparse
import os
import sys
from pathlib import Path

import pandas as pd


def _load_pipeline():
    """Import myotube.pipeline regardless of cwd.

    Snakemake runs this file as a script (``python .../workflow/scripts/aggregate.py``),
    so sys.path[0] is workflow/scripts, not the repo root. Put the repo root (two levels
    up) on sys.path so the shared schema/summary in myotube.pipeline is importable.
    """
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from myotube import pipeline
    return pipeline


_pipeline = _load_pipeline()
summarize_groups = _pipeline.summarize_groups

# Same schema as run_inference.py so an empty run still emits a well-formed file.
CSV_COLUMNS = _pipeline.MEASUREMENT_COLUMNS
SUMMARY_COLUMNS = _pipeline.SUMMARY_COLUMNS


def _atomic_to_csv(df: pd.DataFrame, path: Path, index: bool) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=index)
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="per-batch measurements.csv files")
    ap.add_argument("--out-csv", required=True, help="combined measurements.csv")
    ap.add_argument("--out-summary", required=True, help="combined group_summary.csv")
    args = ap.parse_args()

    frames = []
    for p in args.inputs:
        try:
            df = pd.read_csv(p)
        except pd.errors.EmptyDataError:
            continue  # header-only / empty batch
        if len(df):
            frames.append(df)

    combined = (pd.concat(frames, ignore_index=True)
                if frames else pd.DataFrame(columns=CSV_COLUMNS))
    _atomic_to_csv(combined, Path(args.out_csv), index=False)

    summary = summarize_groups(combined)
    _atomic_to_csv(summary, Path(args.out_summary), index=True)

    print(f"[aggregate] {len(combined)} rows from {len(args.inputs)} batches -> "
          f"{args.out_csv} ; {len(summary)} groups -> {args.out_summary}")


if __name__ == "__main__":
    main()
