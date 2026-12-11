"""Assign the sequential structural categories used for stratified sampling."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

from device_evaluator.categories import assign_structural_category  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    table = pd.read_csv(args.data)
    table["structural_category"] = table.smiles.map(assign_structural_category)
    table["included_in_classifier_evaluation"] = table.structural_category != "others"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
