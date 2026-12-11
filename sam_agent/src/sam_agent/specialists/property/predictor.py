"""Inference-only UniMol ensemble for HOMO, LUMO and dipole moment."""

from __future__ import annotations

import os
from pathlib import Path

import joblib
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from .settings import PropertySettings


class _MoleculeDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index], 0.0


class UniMolEnsemblePredictor:
    def __init__(self, settings: PropertySettings):
        self.settings = settings

    def _device(self) -> torch.device:
        value = self.settings.device
        if value == "auto":
            value = "cuda:0" if torch.cuda.is_available() else "cpu"
        return torch.device(value)

    def _config(self, property_name: str) -> dict:
        path = self.settings.model_dir(property_name) / "config.yaml"
        if not path.is_file():
            raise FileNotFoundError(f"Property model config not found: {path}")
        with path.open(encoding="utf-8") as handle:
            return yaml.safe_load(handle)

    def _prepare_runtime(self) -> None:
        pretrained_dir = self.settings.pretrained_dir()
        required = (
            pretrained_dir / "mol_pre_no_h_220816.pt",
            pretrained_dir / "mol_pre_all_h_220816.pt",
            pretrained_dir / "mol.dict.txt",
        )
        for path in required:
            if not path.is_file():
                raise FileNotFoundError(f"UniMol pretrained weight not found: {path}")
        os.environ["UNIMOL_WEIGHT_DIR"] = str(pretrained_dir)
        from .unimol.weights import weighthub

        weighthub.WEIGHT_DIR = str(pretrained_dir)

    def predict(self, property_name: str, smiles: list[str]) -> np.ndarray:
        self._prepare_runtime()
        config = self._config(property_name)
        from .unimol.data.conformer import ConformerGen
        from .unimol.models.unimol import UniMolModel

        model_dir = self.settings.model_dir(property_name)
        for fold in range(5):
            checkpoint = model_dir / f"model_{fold}.pth"
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Property checkpoint not found: {checkpoint}")
        conformer = ConformerGen(**config)
        features = conformer.transform(smiles)
        dataset = _MoleculeDataset(features)
        device = self._device()
        model = UniMolModel(
            output_dim=1,
            data_type=config.get("data_type", "molecule"),
            remove_hs=config.get("remove_hs", False),
            pooler_dropout=0,
        ).to(device)
        loader = DataLoader(
            dataset,
            batch_size=self.settings.batch_size,
            shuffle=False,
            collate_fn=model.batch_collate_fn,
        )
        fold_predictions = []
        for fold in range(5):
            model.load_pretrained_weights(model_dir / f"model_{fold}.pth", strict=True)
            model.eval()
            predictions = []
            with torch.no_grad():
                for inputs, _ in loader:
                    inputs = {name: tensor.to(device) for name, tensor in inputs.items()}
                    predictions.append(model(**inputs).detach().cpu().numpy())
            fold_predictions.append(np.concatenate(predictions, axis=0))
        prediction = np.mean(fold_predictions, axis=0)
        scaler_path = model_dir / "target_scaler.ss"
        if scaler_path.is_file():
            scaler = joblib.load(scaler_path)
            if scaler is not None:
                prediction = scaler.inverse_transform(prediction)
        return prediction.reshape(-1)
