import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sam_agent.specialists.synthesis import SynthesisAgent, SynthesisSettings
from sam_agent.specialists.synthesis.retro_star.alg.syn_route import SynRoute


class _Planner:
    def __init__(self, result):
        self.result = result

    def plan(self, target):
        return {"target_smiles": target, **self.result}


class SynthesisTests(unittest.TestCase):
    def test_external_asset_directory_mapping(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            "os.environ", {"SAM_SYNTHESIS_ASSET_DIR": directory}, clear=False
        ):
            settings = SynthesisSettings.from_env(ROOT)
            assets = Path(directory).resolve()
            self.assertEqual(
                settings.starting_molecules, assets / "dataset" / "origin_dict.csv"
            )
            self.assertEqual(
                settings.template_rules,
                assets / "one_step_model" / "template_rules_1.dat",
            )
            self.assertEqual(
                settings.one_step_checkpoint,
                assets / "one_step_model" / "saved_rollout_state_1_2048.ckpt",
            )
            self.assertEqual(
                settings.value_checkpoint,
                assets / "saved_models" / "best_epoch_final_4.pt",
            )

    def test_route_found_is_complete(self):
        agent = SynthesisAgent(
            planner=_Planner(
                {
                    "route_status": "route_found",
                    "route": "CCO>0.8>CC.O",
                    "iterations": 4,
                    "route_cost": 0.2,
                    "route_length": 1,
                    "elapsed_seconds": 0.1,
                }
            )
        )
        result = agent("CCO")
        self.assertEqual(result.status, "complete")
        self.assertEqual(result.records[0]["route_status"], "route_found")

    def test_syn_route_serializes_steps_and_terminal_materials(self):
        route = SynRoute("CCO", succ_value=0.2, search_status=0.3)
        route.add_reaction(
            mol="CCO",
            value=0.2,
            template="test-template",
            reactants=["CC", "O"],
            cost=0.2,
        )
        payload = route.to_dict()
        self.assertEqual(payload["target"], "CCO")
        self.assertEqual(payload["steps"][0]["product"], "CCO")
        self.assertEqual(payload["steps"][0]["precursors"], ["CC", "O"])
        self.assertEqual(payload["terminal_materials"], ["CC", "O"])


    def test_terminal_material_is_complete(self):
        agent = SynthesisAgent(
            planner=_Planner(
                {
                    "route_status": "terminal_starting_material",
                    "route": "CCO",
                    "iterations": 0,
                    "route_cost": 0.0,
                    "route_length": 0,
                    "elapsed_seconds": 0.0,
                }
            )
        )
        result = agent("CCO")
        self.assertEqual(result.status, "complete")
        self.assertEqual(result.records[0]["route_status"], "terminal_starting_material")

    def test_not_found_is_partial_without_fabricated_route(self):
        agent = SynthesisAgent(
            planner=_Planner(
                {
                    "route_status": "not_found",
                    "iterations": 60,
                    "elapsed_seconds": 1.0,
                }
            )
        )
        result = agent("CCO")
        self.assertEqual(result.status, "partial")
        self.assertNotIn("route", result.records[0])


if __name__ == "__main__":
    unittest.main()
