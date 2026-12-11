"""Training-table validation and PyTorch dataset utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from torch.utils.data import Dataset

from .tokenizer import SmilesTokenizer


def load_training_table(path: str | Path, tokenizer: SmilesTokenizer, max_length: int = 100):
    table = pd.read_csv(path)
    table.columns = table.columns.str.lower()
    required = {"smiles", "scaffold_smiles", "split"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"Training table is missing columns: {sorted(missing)}")
    table = table.dropna(subset=sorted(required)).reset_index(drop=True)
    valid_rows = []
    for index, row in table.iterrows():
        try:
            molecule_length = len(tokenizer.tokenize(row.smiles))
            scaffold_length = len(tokenizer.tokenize(row.scaffold_smiles))
        except ValueError:
            continue
        if molecule_length <= max_length and scaffold_length <= max_length:
            valid_rows.append(index)
    return table.loc[valid_rows].reset_index(drop=True)


class ScaffoldSmilesDataset(Dataset):
    def __init__(
        self,
        table: pd.DataFrame,
        tokenizer: SmilesTokenizer,
        max_length: int = 100,
        augmentation_probability: float = 0.0,
    ):
        self.table = table.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.augmentation_probability = augmentation_probability

    def __len__(self):
        return len(self.table)

    @staticmethod
    def _randomize(smiles: str) -> str:
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            return smiles
        order = np.arange(molecule.GetNumAtoms())
        np.random.shuffle(order)
        randomized = Chem.RenumberAtoms(molecule, order.tolist())
        return Chem.MolToSmiles(randomized, canonical=False, isomericSmiles=True)

    def __getitem__(self, index):
        row = self.table.iloc[index]
        smiles = str(row.smiles)
        if self.augmentation_probability and np.random.random() < self.augmentation_probability:
            candidate = self._randomize(smiles)
            try:
                self.tokenizer.encode(candidate, self.max_length)
                smiles = candidate
            except ValueError:
                pass
        encoded = self.tokenizer.encode(smiles, self.max_length)
        scaffold = self.tokenizer.encode(str(row.scaffold_smiles), self.max_length)
        return (
            torch.tensor(encoded[:-1], dtype=torch.long),
            torch.tensor(encoded[1:], dtype=torch.long),
            torch.tensor(scaffold, dtype=torch.long),
        )
