"""Run the released 100-model device-performance ensemble on a CSV table."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

from device_evaluator.features import DeviceFeatureTransformer  # noqa: E402

LABEL_NAMES = {0: "low", 1: "medium", 2: "high"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--scalers", type=Path, required=True)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--training-data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    table = pd.read_csv(args.input)
    with args.models.open("rb") as handle:
        models = pickle.load(handle)
    with args.scalers.open("rb") as handle:
        scalers = pickle.load(handle)
    imputation_values = {}
    if args.metadata:
        imputation_values = json.loads(args.metadata.read_text(encoding="utf-8")).get(
            "imputation_values", {}
        )
    elif args.training_data:
        training = pd.read_csv(args.training_data)
        imputation_values = {
            column: float(training[column].mean())
            for column in ["Cs_ratio", "FA_ratio", "Br_ratio", "PVK_Eg", "ITO", "FTO", "NiO", "SnO2", "ZnO", "TiO2"]
        }
    elif table[["FA_ratio", "Br_ratio"]].isna().any().any():
        raise ValueError(
            "Input contains missing ion ratios; provide --metadata or --training-data for imputation"
        )
    transformer = DeviceFeatureTransformer(scalers, imputation_values)
    features = transformer.transform(table, "full")
    # The released SVC objects were fitted from a pandas table, whereas the
    # assembled inference matrix is a NumPy array.  This does not change the
    # prediction, but recent scikit-learn versions emit a feature-name warning.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="X does not have valid feature names", category=UserWarning
        )
        predictions = np.vstack([model.predict(features) for model in models])
    mean_prediction = predictions.mean(axis=0)
    labels = np.where(mean_prediction < 0.5, 0, np.where(mean_prediction < 1.5, 1, 2))
    output = table.copy()
    output["ensemble_mean_label"] = mean_prediction
    output["predicted_label"] = labels.astype(int)
    output["predicted_class"] = output.predicted_label.map(LABEL_NAMES)
    output["ensemble_size"] = len(models)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
