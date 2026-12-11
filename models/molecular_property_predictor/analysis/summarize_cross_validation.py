"""Summarize fold-level regression metrics using sample standard deviations."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

METRICS = ["mae", "mse", "rmse", "r2", "pearson_r", "spearman_r"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold-metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    table = pd.read_csv(args.fold_metrics)
    required = {"target", "unit", "fold", "n", *METRICS}
    if not required.issubset(table.columns):
        raise ValueError(f"Fold metric table requires columns: {sorted(required)}")
    rows = []
    for (target, unit), group in table.groupby(["target", "unit"], sort=False):
        row = {"target": target, "unit": unit, "folds": group.fold.nunique(), "total_n": int(group.n.sum())}
        for metric in METRICS:
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_sd"] = group[metric].std(ddof=1)
        rows.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
