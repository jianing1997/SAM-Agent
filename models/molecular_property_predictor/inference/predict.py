"""Run the released five-fold HOMO, LUMO and dipole-moment ensembles."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

MODEL_DIRS = {"HOMO": "homo", "LUMO": "lumo", "DM": "dipole_moment"}
UNITS = {"HOMO": "eV", "LUMO": "eV", "DM": "D"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--backbone-dir", type=Path, required=True)
    parser.add_argument("--properties", nargs="+", choices=sorted(MODEL_DIRS), default=sorted(MODEL_DIRS))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ["UNIMOL_WEIGHT_DIR"] = str(args.backbone_dir.resolve())
    from unimol_tools import MolPredict

    table = pd.read_csv(args.input)
    if "SMILES" not in table.columns:
        raise ValueError("Input CSV must contain a SMILES column")
    canonical, valid = [], []
    for value in table.SMILES:
        molecule = Chem.MolFromSmiles(str(value))
        valid.append(molecule is not None)
        canonical.append(Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True) if molecule else None)
    table["canonical_SMILES"] = canonical
    table["valid_SMILES"] = valid
    valid_smiles = table.loc[table.valid_SMILES, "canonical_SMILES"].tolist()
    for property_name in dict.fromkeys(args.properties):
        model_dir = args.weights_dir / MODEL_DIRS[property_name]
        predictor = MolPredict(load_model=str(model_dir))
        values = predictor.predict(valid_smiles)
        output = pd.Series(index=table.index, dtype=float)
        output.loc[table.valid_SMILES] = values.reshape(-1)
        table[f"predicted_{property_name}"] = output
        table[f"{property_name}_unit"] = UNITS[property_name]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
