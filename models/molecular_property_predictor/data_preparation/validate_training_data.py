"""Validate molecular property training tables before five-fold training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    table = pd.read_csv(args.data)
    if "SMILES" not in table.columns:
        raise ValueError("Training table must contain a SMILES column")
    target_columns = [column for column in table.columns if column.startswith("TARGET")]
    if not target_columns:
        raise ValueError("Training table must contain at least one TARGET column")
    valid_smiles = table.SMILES.map(lambda value: Chem.MolFromSmiles(str(value)) is not None)
    finite_targets = np.isfinite(table[target_columns].to_numpy(dtype=float)).all(axis=1)
    summary = {
        "file": str(args.data),
        "records": len(table),
        "target_columns": target_columns,
        "missing_smiles": int(table.SMILES.isna().sum()),
        "invalid_smiles": int((~valid_smiles).sum()),
        "non_finite_target_rows": int((~finite_targets).sum()),
        "duplicate_smiles": int(table.SMILES.duplicated().sum()),
    }
    payload = json.dumps(summary, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
