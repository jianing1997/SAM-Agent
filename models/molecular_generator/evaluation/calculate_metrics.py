"""Calculate validity, uniqueness, scaffold-match, and novelty metrics."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


def canonical(value):
    molecule = Chem.MolFromSmiles(str(value))
    return Chem.MolToSmiles(molecule, canonical=True) if molecule else None


def murcko(value):
    molecule = Chem.MolFromSmiles(str(value))
    if molecule is None:
        return None
    scaffold = MurckoScaffold.GetScaffoldForMol(molecule)
    return Chem.MolToSmiles(scaffold, canonical=True) if scaffold.GetNumAtoms() else ""


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated", type=Path, required=True)
    parser.add_argument("--training-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--group-columns", nargs="+", default=["scaffold_id"])
    return parser.parse_args()


def main():
    args = parse_args()
    generated = pd.read_csv(args.generated)
    training = pd.read_csv(args.training_data)
    training.columns = training.columns.str.lower()
    if "split" not in training.columns or "smiles" not in training.columns:
        raise ValueError("Training data must contain 'smiles' and 'split' columns")
    training = training[training.split.str.lower() == "train"]
    reference = {value for value in training.smiles.map(canonical) if value}
    generated["canonical_smiles"] = generated.raw_smiles.map(canonical)
    generated["valid"] = generated.canonical_smiles.notna()
    generated["murcko_smiles"] = generated.canonical_smiles.map(murcko)
    generated["input_murcko"] = generated.scaffold_smiles.map(canonical)
    metrics = []
    group_key = args.group_columns[0] if len(args.group_columns) == 1 else args.group_columns
    for keys, group in generated.groupby(group_key, dropna=False):
        keys = (keys,) if len(args.group_columns) == 1 else keys
        valid = group[group.valid]
        unique = valid.drop_duplicates("canonical_smiles")
        attempts, valid_count, unique_count = len(group), len(valid), len(unique)
        matches = int((unique.murcko_smiles == unique.input_murcko).sum())
        novel = int((~unique.canonical_smiles.isin(reference)).sum())
        row = dict(zip(args.group_columns, keys))
        row.update(
            {
                "generation_attempt_count": attempts,
                "valid_count": valid_count,
                "unique_valid_count": unique_count,
                "exact_scaffold_match_count": matches,
                "novel_unique_count": novel,
                "validity_percent": 100 * valid_count / attempts if attempts else 0.0,
                "uniqueness_percent": 100 * unique_count / valid_count if valid_count else None,
                "scaffold_match_percent": 100 * matches / unique_count if unique_count else None,
                "novelty_percent": 100 * novel / unique_count if unique_count else None,
            }
        )
        metrics.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
