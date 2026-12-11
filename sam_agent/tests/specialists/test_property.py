import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sam_agent.specialists.property import PropertyAgent, PropertySettings


class _Predictor:
    def predict(self, property_name, smiles):
        values = {"HOMO": -5.5, "LUMO": -2.1, "DM": 3.2}
        return np.full(len(smiles), values[property_name])


class PropertyTests(unittest.TestCase):
    def test_zenodo_directory_mapping(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            "os.environ", {"SAM_PROPERTY_ZENODO_DIR": directory}, clear=False
        ):
            settings = PropertySettings.from_env(ROOT)
            package = Path(directory).resolve()
            self.assertEqual(settings.pretrained_dir(), package / "model_weights" / "unimol_backbone")
            self.assertEqual(settings.model_dir("HOMO"), package / "model_weights" / "fine_tuned" / "homo")
            self.assertEqual(settings.model_dir("DM"), package / "model_weights" / "fine_tuned" / "dipole_moment")

    def test_predictions_are_direct_records(self):
        result = PropertyAgent(predictor=_Predictor())(
            ["c1ccccc1"], ["HOMO", "DM"], labels=["benzene"]
        )
        self.assertEqual(result.status, "complete")
        self.assertEqual(result.records[0]["HOMO"], -5.5)
        self.assertEqual(result.records[0]["HOMO_unit"], "eV")
        self.assertEqual(result.records[0]["DM_unit"], "D")
        self.assertNotIn("generated", result.records[0])

    def test_invalid_smiles_is_preserved(self):
        result = PropertyAgent(predictor=_Predictor())(
            ["c1ccccc1", "not-a-smiles"], ["LUMO"]
        )
        self.assertEqual(result.status, "partial")
        self.assertEqual(len(result.records), 1)
        self.assertEqual(len(result.invalid_records), 1)


if __name__ == "__main__":
    unittest.main()
