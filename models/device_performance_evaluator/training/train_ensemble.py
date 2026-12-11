"""Train the 100-model linear-SVM ensemble used by the deployed evaluator."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.svm import SVC

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

from device_evaluator.categories import assign_structural_category  # noqa: E402
from device_evaluator.features import DeviceFeatureTransformer  # noqa: E402
from device_evaluator.splitting import category_stratified_split  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--models-output", type=Path, required=True)
    parser.add_argument("--scalers-output", type=Path, required=True)
    parser.add_argument("--metadata-output", type=Path, required=True)
    parser.add_argument("--models", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    table = pd.read_csv(args.data)
    table["structural_category"] = table.smiles.map(assign_structural_category)
    transformer = DeviceFeatureTransformer().fit(table)
    all_features = transformer.transform(table, "full")
    included_mask = table.structural_category != "others"
    included = table.loc[included_mask].reset_index(drop=True)
    features = all_features[included_mask.to_numpy()]
    labels = included.label.to_numpy(dtype=int)
    rng = np.random.RandomState(args.seed)
    models = []
    for _ in range(args.models):
        train_indices, _ = category_stratified_split(included, rng)
        model = SVC(C=50, kernel="linear", gamma=0.0001)
        model.fit(features[train_indices], labels[train_indices])
        models.append(model)
    args.models_output.parent.mkdir(parents=True, exist_ok=True)
    with args.models_output.open("wb") as handle:
        pickle.dump(models, handle)
    args.scalers_output.parent.mkdir(parents=True, exist_ok=True)
    with args.scalers_output.open("wb") as handle:
        pickle.dump(transformer.scaler_dict, handle)
    metadata = {
        "ensemble_size": len(models),
        "seed": args.seed,
        "included_records": len(included),
        "excluded_others_records": int((~included_mask).sum()),
        "imputation_values": transformer.imputation_values,
        "feature_count": features.shape[1],
        "model": {"type": "SVC", "C": 50, "kernel": "linear", "gamma": 0.0001},
    }
    args.metadata_output.parent.mkdir(parents=True, exist_ok=True)
    args.metadata_output.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
