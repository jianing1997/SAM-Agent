"""Calculate regression metrics from released property prediction tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def metrics(reference, predicted):
    reference = np.asarray(reference, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    mask = np.isfinite(reference) & np.isfinite(predicted)
    reference, predicted = reference[mask], predicted[mask]
    mse = mean_squared_error(reference, predicted)
    return {
        "n": len(reference),
        "mae": mean_absolute_error(reference, predicted),
        "mse": mse,
        "rmse": np.sqrt(mse),
        "r2": r2_score(reference, predicted),
        "pearson_r": pearsonr(reference, predicted).statistic,
        "spearman_r": spearmanr(reference, predicted).statistic,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--reference-column", required=True)
    parser.add_argument("--prediction-column", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--unit", required=True)
    parser.add_argument("--fold-column")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    table = pd.read_csv(args.predictions)
    rows = []
    if args.fold_column:
        for fold, group in table.groupby(args.fold_column):
            row = {"target": args.target, "unit": args.unit, "fold": fold}
            row.update(metrics(group[args.reference_column], group[args.prediction_column]))
            rows.append(row)
    else:
        row = {"target": args.target, "unit": args.unit}
        row.update(metrics(table[args.reference_column], table[args.prediction_column]))
        rows.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
