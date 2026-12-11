"""Reconstruct regression boundaries and Low/Medium/High PCE labels."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

from device_evaluator.labels import assign_performance_labels, fit_label_boundaries  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-records", type=Path, required=True)
    parser.add_argument("--minimum-pce", type=float, default=15.0)
    parser.add_argument("--labels-output", type=Path, required=True)
    parser.add_argument("--parameters-output", type=Path, required=True)
    args = parser.parse_args()
    table = pd.read_csv(args.raw_records)
    retained = table[table.PCE >= args.minimum_pce].reset_index(drop=True)
    boundaries = fit_label_boundaries(retained)
    labelled = assign_performance_labels(retained, boundaries)
    args.labels_output.parent.mkdir(parents=True, exist_ok=True)
    labelled.to_csv(args.labels_output, index=False)
    args.parameters_output.parent.mkdir(parents=True, exist_ok=True)
    args.parameters_output.write_text(
        json.dumps(boundaries, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
