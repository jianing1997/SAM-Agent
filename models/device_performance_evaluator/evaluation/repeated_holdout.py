"""Run 200 category-stratified holdouts with probabilistic linear SVMs."""

from __future__ import annotations

import argparse
import json
import sys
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
from sklearn.svm import SVC

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

from device_evaluator.categories import assign_structural_category  # noqa: E402
from device_evaluator.features import DeviceFeatureTransformer  # noqa: E402
from device_evaluator.splitting import category_stratified_split  # noqa: E402

CLASS_NAMES = {0: "Low PCE", 1: "Medium PCE", 2: "High PCE"}
CLASS_KEYS = {0: "low", 1: "medium", 2: "high"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    table = pd.read_csv(args.data)
    table["structural_category"] = table.smiles.map(assign_structural_category)
    transformer = DeviceFeatureTransformer().fit(table)
    all_features = transformer.transform(table, "full")
    included_mask = table.structural_category != "others"
    table = table.loc[included_mask].reset_index(drop=True)
    features = all_features[included_mask.to_numpy()]
    labels = table.label.to_numpy(dtype=int)
    np.random.seed(args.seed)
    mean_fpr = np.linspace(0.0, 1.0, 200)
    tpr_values = {label: [] for label in CLASS_NAMES}
    auc_values = {label: [] for label in CLASS_NAMES}
    prediction_rows, metric_rows = [], []
    pooled_true, pooled_pred = [], []
    for repeat in range(args.repeats):
        train_indices, test_indices = category_stratified_split(table, np.random)
        model = SVC(C=50, kernel="linear", gamma=0.0001, probability=True)
        model.fit(features[train_indices], labels[train_indices])
        predicted = model.predict(features[test_indices])
        probabilities = model.predict_proba(features[test_indices])
        true = labels[test_indices]
        pooled_true.extend(true.tolist())
        pooled_pred.extend(predicted.tolist())
        precision, recall, f1, _ = precision_recall_fscore_support(
            true, predicted, labels=[0, 1, 2], zero_division=0
        )
        row = {
            "repeat": repeat,
            "n_train": len(train_indices),
            "n_test": len(test_indices),
            "accuracy": accuracy_score(true, predicted),
            "balanced_accuracy": balanced_accuracy_score(true, predicted),
            "macro_f1": f1_score(true, predicted, average="macro"),
        }
        for label in CLASS_NAMES:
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
        for local_index, table_index in enumerate(test_indices):
            record = table.iloc[table_index]
            prediction_rows.append(
                {
                    "repeat": repeat,
                    "index_number": record.index_number,
                    "name": record["name"],
                    "smiles": record.smiles,
                    "structural_category": record.structural_category,
                    "true_label": int(true[local_index]),
                    "predicted_label": int(predicted[local_index]),
                    "probability_low": probabilities[local_index, 0],
                    "probability_medium": probabilities[local_index, 1],
                    "probability_high": probabilities[local_index, 2],
                }
            )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(prediction_rows).to_csv(
        args.output_dir / "test_predictions_all_repeats.csv", index=False
    )
    pd.DataFrame(metric_rows).to_csv(
        args.output_dir / "split_level_metrics.csv", index=False
    )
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
                "n_repeated_holdouts": args.repeats,
            }
        )
    curve_table.to_csv(args.output_dir / "roc_curve_source_data.csv", index=False)
    pd.DataFrame(auc_rows).to_csv(args.output_dir / "roc_auc_summary.csv", index=False)
    matrix = confusion_matrix(pooled_true, pooled_pred, labels=[0, 1, 2]).astype(float)
    matrix /= matrix.sum(axis=1, keepdims=True)
    matrix_rows = []
    for true_label in CLASS_NAMES:
        for predicted_label in CLASS_NAMES:
            fraction = matrix[true_label, predicted_label]
            matrix_rows.append(
                {
                    "true_label": true_label,
                    "true_class": CLASS_NAMES[true_label],
                    "predicted_label": predicted_label,
                    "predicted_class": CLASS_NAMES[predicted_label],
                    "mean_row_normalized_fraction": fraction,
                    "mean_row_normalized_percent": 100 * fraction,
                }
            )
    pd.DataFrame(matrix_rows).to_csv(
        args.output_dir / "normalized_confusion_matrix.csv", index=False
    )
    metadata = {
        "dataset_records_total": int(len(included_mask)),
        "dataset_records_included": len(table),
        "repeated_holdouts": args.repeats,
        "random_seed": args.seed,
        "training_records_per_holdout": len(train_indices),
        "test_records_per_holdout": len(test_indices),
        "model": {"type": "SVC", "C": 50, "kernel": "linear", "gamma": 0.0001, "probability": True},
    }
    (args.output_dir / "evaluation_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
