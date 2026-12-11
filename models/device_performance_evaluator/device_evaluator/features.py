"""Feature construction for device-performance SVM classifiers."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.preprocessing import MinMaxScaler

ION_FEATURES = ("Cs_ratio", "FA_ratio", "Br_ratio")
SUBSTRATE_FEATURES = ("ITO", "FTO", "NiO", "SnO2", "ZnO", "TiO2")
DEVICE_FEATURES = (*ION_FEATURES, "Bandgap", *SUBSTRATE_FEATURES)
FEATURE_SETS = {
    "sam": ("ecfp",),
    "sam_perovskite": ("ions", "bandgap", "ecfp"),
    "full": ("ions", "bandgap", "substrate", "ecfp"),
}


def ecfp_matrix(smiles_values) -> np.ndarray:
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    rows = []
    for value in smiles_values:
        molecule = Chem.MolFromSmiles(str(value))
        if molecule is None:
            raise ValueError(f"Invalid SMILES: {value}")
        rows.append(generator.GetFingerprintAsNumPy(molecule).astype(float))
    return np.vstack(rows)


class DeviceFeatureTransformer:
    def __init__(self, scaler_dict=None, imputation_values=None):
        self.scaler_dict = scaler_dict or {}
        self.imputation_values = imputation_values or {}

    def fit(self, table: pd.DataFrame):
        numeric = table.loc[:, [*ION_FEATURES, "PVK_Eg", *SUBSTRATE_FEATURES]].copy()
        for column in numeric.columns:
            value = float(numeric[column].mean())
            self.imputation_values[column] = value
            numeric[column] = numeric[column].fillna(value)
            scaler_name = "Bandgap" if column == "PVK_Eg" else column
            scaler = MinMaxScaler().fit(numeric[[column]])
            self.scaler_dict[scaler_name] = scaler
        return self

    def _scaled(self, table: pd.DataFrame, column: str) -> np.ndarray:
        scaler_name = "Bandgap" if column == "PVK_Eg" else column
        if scaler_name not in self.scaler_dict:
            raise ValueError(f"Missing fitted scaler: {scaler_name}")
        values = table[[column]].copy()
        fill_value = self.imputation_values.get(column)
        if values[column].isna().any():
            if fill_value is None:
                raise ValueError(f"Missing imputation value for {column}")
            values[column] = values[column].fillna(fill_value)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="X does not have valid feature names", category=UserWarning
            )
            return self.scaler_dict[scaler_name].transform(values).reshape(-1, 1)

    def transform(self, table: pd.DataFrame, feature_set: str = "full") -> np.ndarray:
        if feature_set not in FEATURE_SETS:
            raise ValueError(f"Unknown feature set: {feature_set}")
        blocks = []
        components = FEATURE_SETS[feature_set]
        if "ions" in components:
            blocks.extend(self._scaled(table, column) for column in ION_FEATURES)
        if "bandgap" in components:
            blocks.append(self._scaled(table, "PVK_Eg"))
        if "substrate" in components:
            blocks.extend(self._scaled(table, column) for column in SUBSTRATE_FEATURES)
        if "ecfp" in components:
            blocks.append(ecfp_matrix(table.smiles))
        return np.concatenate(blocks, axis=1)

    def fit_transform(self, table: pd.DataFrame, feature_set: str = "full") -> np.ndarray:
        return self.fit(table).transform(table, feature_set)
