"""Feature construction used by the released device SVM ensemble."""

from __future__ import annotations

import warnings

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem


DEVICE_FEATURES = (
    "Cs_ratio",
    "FA_ratio",
    "Br_ratio",
    "Bandgap",
    "ITO",
    "FTO",
    "NiO",
    "SnO2",
    "ZnO",
    "TiO2",
)
SUBSTRATES = ("ITO", "FTO", "NiO", "SnO2", "ZnO", "TiO2")


def ecfp(smiles: str) -> np.ndarray:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    fingerprint = AllChem.GetMorganFingerprintAsBitVect(
        molecule, radius=2, nBits=2048
    )
    return np.fromiter((int(bit) for bit in fingerprint.ToBitString()), dtype=float)


def normalized_device_features(
    *,
    Cs_ratio: float,
    FA_ratio: float,
    Br_ratio: float,
    PVK_Eg: float,
    substrate: str,
    scalers: dict,
) -> np.ndarray:
    missing = [name for name in DEVICE_FEATURES if name not in scalers]
    if missing:
        raise ValueError(f"Device scaler asset is missing: {', '.join(missing)}")
    values = {
        "Cs_ratio": Cs_ratio,
        "FA_ratio": FA_ratio,
        "Br_ratio": Br_ratio,
        "Bandgap": PVK_Eg,
        **{name: float(name == substrate) for name in SUBSTRATES},
    }
    normalized = []
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="X does not have valid feature names", category=UserWarning
        )
        for name in DEVICE_FEATURES:
            normalized.append(float(scalers[name].transform([[values[name]]])[0, 0]))
    return np.asarray(normalized, dtype=float)


def build_features(
    smiles: str,
    *,
    Cs_ratio: float,
    FA_ratio: float,
    Br_ratio: float,
    PVK_Eg: float,
    substrate: str,
    scalers: dict,
) -> np.ndarray:
    device = normalized_device_features(
        Cs_ratio=Cs_ratio,
        FA_ratio=FA_ratio,
        Br_ratio=Br_ratio,
        PVK_Eg=PVK_Eg,
        substrate=substrate,
        scalers=scalers,
    )
    return np.concatenate((device, ecfp(smiles))).reshape(1, -1)
