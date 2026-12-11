"""Summarize final and best validation losses from the released training curves."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curves", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    curves = pd.read_csv(args.curves)
    required = {"model_id", "dataset_id", "initialization", "split", "step", "loss"}
    if not required.issubset(curves.columns):
        raise ValueError(f"Curve table requires columns: {sorted(required)}")
    rows = []
    for keys, group in curves.groupby(["model_id", "dataset_id", "initialization"]):
        validation = group[group.split.str.lower() == "validation"].sort_values("step")
        training = group[group.split.str.lower() == "train"].sort_values("step")
        rows.append(
            {
                "model_id": keys[0],
                "dataset_id": keys[1],
                "initialization": keys[2],
                "final_train_loss": training.loss.iloc[-1] if not training.empty else None,
                "final_validation_loss": validation.loss.iloc[-1] if not validation.empty else None,
                "best_validation_loss": validation.loss.min() if not validation.empty else None,
                "best_validation_step": validation.loc[validation.loss.idxmin(), "step"] if not validation.empty else None,
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
