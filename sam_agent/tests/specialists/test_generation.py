import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rdkit import Chem

from sam_agent.specialists.generation import GenerationAgent, GenerationSettings
from sam_agent.specialists.generation.chemistry import (
    canonical_smiles,
    normalize_anchor,
    validate_candidate,
)
from sam_agent.specialists.generation.model import ScaffoldConditionedGPT


class _DeterministicAgent(GenerationAgent):
    def _load(self):
        self._vocabulary = json.loads(
            self.settings.vocabulary_path.read_text(encoding="utf-8")
        )
        self._model = object()
        self._device = "cpu"

    def _sample_batch(self, anchor_tokens, scaffold_tokens, batch_size):
        return ["O=P(O)(O)Cc1ccccc1"] * batch_size


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        asset_dir = self.root / "assets" / "generation"
        asset_dir.mkdir(parents=True)
        source_vocab = ROOT / "configs" / "generator_vocabulary.json"
        self.vocab_path = asset_dir / "vocabulary.json"
        self.vocab_path.write_bytes(source_vocab.read_bytes())
        self.settings = GenerationSettings(
            model_path=asset_dir / "sam_gpt.pt",
            vocabulary_path=self.vocab_path,
            device="cpu",
        )

    def tearDown(self):
        self.temporary.cleanup()

    def test_inference_architecture_uses_released_dimensions(self):
        model = ScaffoldConditionedGPT()
        self.assertEqual(model.vocab_size, 117)
        self.assertEqual(model.block_size, 100)
        self.assertEqual(model.scaffold_length, 100)

    def test_specialist_uses_project_settings(self):
        agent = GenerationAgent(self.settings)
        self.assertEqual(agent.settings, self.settings)

    def test_constraint_normalization_and_screening(self):
        scaffold = Chem.MolFromSmiles("c1ccccc1")
        anchor = Chem.MolFromSmiles("O=P(O)(O)")
        self.assertEqual(normalize_anchor("P(=O)(O)O"), "O=P(O)(O)")
        self.assertEqual(
            canonical_smiles("c1ccccc1"), Chem.MolToSmiles(scaffold, canonical=True)
        )
        self.assertIsNotNone(
            validate_candidate("O=P(O)(O)Cc1ccccc1", scaffold, anchor)
        )
        self.assertIsNone(validate_candidate("O=P(O)(O)CC", scaffold, anchor))

    def test_agent_returns_only_unique_model_candidates(self):
        agent = _DeterministicAgent(self.settings)
        result = agent(2, ["c1ccccc1"], "O=P(O)(O)")
        self.assertEqual(result.status, "partial")
        self.assertEqual(len(result.records), 1)
        self.assertIn("1 of 2", result.message)
        self.assertEqual(result.records[0]["generation_method"], "sam_gpt")
        self.assertFalse(result.records[0]["synthesizability_validated"])

    def test_invalid_scaffold_is_an_explicit_error(self):
        agent = _DeterministicAgent(self.settings)
        result = agent(1, [""], "O=P(O)(O)")
        self.assertEqual(result.status, "error")


if __name__ == "__main__":
    unittest.main()
