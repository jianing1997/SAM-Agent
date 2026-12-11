import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
from sklearn.preprocessing import MinMaxScaler


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sam_agent.specialists.device import DeviceAgent, DeviceSettings
from sam_agent.specialists.device.features import DEVICE_FEATURES, build_features


class _FixedModel:
    def __init__(self, label):
        self.label = label

    def predict(self, features):
        return np.asarray([self.label])


def _scalers():
    return {
        name: MinMaxScaler().fit(np.asarray([[0.0], [2.0]]))
        for name in DEVICE_FEATURES
    }


class DeviceTests(unittest.TestCase):
    def test_zenodo_directory_mapping(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            "os.environ", {"SAM_DEVICE_ZENODO_DIR": directory}, clear=False
        ):
            settings = DeviceSettings.from_env(ROOT)
            self.assertEqual(settings.model_path, Path(directory).resolve() / "model_weights" / "trained_models.pkl")
            self.assertEqual(settings.scaler_path, Path(directory).resolve() / "model_weights" / "scaler_dict.pkl")

    def test_feature_vector_matches_model_width(self):
        features = build_features(
            "O=P(O)(O)Cc1ccccc1",
            Cs_ratio=0.05,
            FA_ratio=0.9,
            Br_ratio=0.15,
            PVK_Eg=1.56,
            substrate="NiO",
            scalers=_scalers(),
        )
        self.assertEqual(features.shape, (1, 2058))

    def test_ensemble_classification(self):
        models = [_FixedModel(2) for _ in range(100)]
        agent = DeviceAgent(models=models, scalers=_scalers())
        result = agent(
            ["O=P(O)(O)Cc1ccccc1"],
            Cs_ratio=0.05,
            FA_ratio=0.9,
            Br_ratio=0.15,
            PVK_Eg=1.56,
            substrate="NiO",
        )
        self.assertEqual(result.status, "complete")
        self.assertEqual(result.records[0]["efficiency_class"], "high")
        self.assertEqual(result.records[0]["ensemble_size"], 100)

    def test_invalid_smiles_is_reported_without_fallback(self):
        agent = DeviceAgent(models=[_FixedModel(1)] * 100, scalers=_scalers())
        result = agent(
            ["not-a-smiles"],
            Cs_ratio=0.05,
            FA_ratio=0.9,
            Br_ratio=0.15,
            PVK_Eg=1.56,
            substrate="NiO",
        )
        self.assertEqual(result.status, "partial")
        self.assertEqual(result.records, [])
        self.assertEqual(len(result.invalid_records), 1)


if __name__ == "__main__":
    unittest.main()
