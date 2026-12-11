"""Convert the paired frontier-orbital table to a single Uni-Mol target table."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

TARGET_COLUMNS = {"HOMO": "HOMO(eV)", "LUMO": "LUMO(eV)"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--target", choices=sorted(TARGET_COLUMNS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    table = pd.read_csv(args.input)
    target_column = TARGET_COLUMNS[args.target]
    required = {"SMILES", target_column}
    if not required.issubset(table.columns):
        raise ValueError(f"Input table requires columns: {sorted(required)}")
    output = table.loc[:, ["SMILES", target_column]].rename(
        columns={target_column: "TARGET"}
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
