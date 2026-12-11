import ast
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sam_agent.architecture import AUXILIARY_NAMES, RUNTIME_NAMES, SPECIALIST_NAMES


class ArchitectureContractTests(unittest.TestCase):
    def test_exact_six_plus_two(self):
        self.assertEqual(len(SPECIALIST_NAMES), 6)
        self.assertEqual(len(AUXILIARY_NAMES), 2)
        self.assertEqual(len(RUNTIME_NAMES), 8)
        self.assertEqual(len(set(RUNTIME_NAMES)), 8)

    def test_expected_entity_names(self):
        self.assertEqual(
            RUNTIME_NAMES,
            (
                "literature_agent",
                "generation_agent",
                "property_agent",
                "device_agent",
                "synthesis_agent",
                "cheminformatics_agent",
                "web_search",
                "python_executor",
            ),
        )

    def test_one_central_agent_executor(self):
        count = 0
        for path in (ROOT / "src").rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "AgentExecutor":
                    count += 1
        self.assertEqual(count, 1)

    def test_no_fixed_workflow_or_benchmark_routing(self):
        source = "\n".join(
            path.read_text(encoding="utf-8", errors="replace")
            for path in (ROOT / "src").rglob("*.py")
        )
        forbidden = (
            "Candidate_Evidence_Bundle",
            "Property_Table",
            "task_family",
            "fixed_name_then_generate",
            "fixed_generate_then_predict",
        )
        for token in forbidden:
            self.assertNotIn(token, source)


if __name__ == "__main__":
    unittest.main()

