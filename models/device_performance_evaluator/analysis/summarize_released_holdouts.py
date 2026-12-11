"""Recalculate final holdout summaries from released per-record predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_curve,
)

CLASS_NAMES = {0: "Low PCE", 1: "Medium PCE", 2: "High PCE"}
CLASS_KEYS = {0: "low", 1: "medium", 2: "high"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--grid-points", type=int, default=200)
    args = parser.parse_args()
    table = pd.read_csv(args.predictions)
    probability_columns = ["probability_low", "probability_medium", "probability_high"]
    required = {"repeat", "true_label", "predicted_label", *probability_columns}
    if not required.issubset(table.columns):
        raise ValueError(f"Prediction table requires columns: {sorted(required)}")
    mean_fpr = np.linspace(0.0, 1.0, args.grid_points)
    tpr_values = {label: [] for label in CLASS_NAMES}
    auc_values = {label: [] for label in CLASS_NAMES}
    metric_rows = []
    for repeat, group in table.groupby("repeat", sort=True):
        true = group.true_label.to_numpy(dtype=int)
        predicted = group.predicted_label.to_numpy(dtype=int)
        probabilities = group[probability_columns].to_numpy(dtype=float)
        precision, recall, f1, _ = precision_recall_fscore_support(
            true, predicted, labels=[0, 1, 2], zero_division=0
        )
        row = {
            "repeat": repeat,
            "n_train": 146 - len(group),
            "n_test": len(group),
            "accuracy": accuracy_score(true, predicted),
            "balanced_accuracy": balanced_accuracy_score(true, predicted),
            "macro_f1": f1_score(true, predicted, average="macro"),
        }
        for label, name in CLASS_NAMES.items():
            key = CLASS_KEYS[label]
            binary = (true == label).astype(int)
            row[f"precision_{key}"] = precision[label]
            row[f"recall_{key}"] = recall[label]
            row[f"f1_{key}"] = f1[label]
            row[f"pr_auc_{key}"] = average_precision_score(
                binary, probabilities[:, label]
            )
            fpr, tpr, _ = roc_curve(binary, probabilities[:, label])
            auc_values[label].append(auc(fpr, tpr))
            interpolated = np.interp(mean_fpr, fpr, tpr)
            tpr_values[label].append(interpolated)
        metric_rows.append(row)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metric_rows).to_csv(args.output_dir / "split_level_metrics.csv", index=False)
    curve_table = pd.DataFrame({"false_positive_rate": mean_fpr})
    auc_rows = []
    for label, name in CLASS_NAMES.items():
        key = CLASS_KEYS[label]
        tprs = np.vstack(tpr_values[label])
        curve_table[f"tpr_mean_{key}"] = tprs.mean(axis=0)
        curve_table[f"tpr_sd_{key}"] = tprs.std(axis=0, ddof=1)
        auc_rows.append(
            {
                "class_label": label,
                "class_name": name,
                "roc_auc_mean": np.mean(auc_values[label]),
                "roc_auc_sd_across_repeats": np.std(auc_values[label], ddof=1),
                "n_repeated_holdouts": len(metric_rows),
            }
        )
    curve_table.to_csv(args.output_dir / "roc_curve_source_data.csv", index=False)
    pd.DataFrame(auc_rows).to_csv(args.output_dir / "roc_auc_summary.csv", index=False)
    matrix = confusion_matrix(
        table.true_label, table.predicted_label, labels=[0, 1, 2]
    ).astype(float)
    matrix /= matrix.sum(axis=1, keepdims=True)
    rows = []
    for true_label, true_name in CLASS_NAMES.items():
        for predicted_label, predicted_name in CLASS_NAMES.items():
            fraction = matrix[true_label, predicted_label]
            rows.append(
                {
                    "true_label": true_label,
                    "true_class": true_name,
                    "predicted_label": predicted_label,
                    "predicted_class": predicted_name,
                    "mean_row_normalized_fraction": fraction,
                    "mean_row_normalized_percent": 100 * fraction,
                }
            )
    pd.DataFrame(rows).to_csv(args.output_dir / "normalized_confusion_matrix.csv", index=False)


if __name__ == "__main__":
    main()
