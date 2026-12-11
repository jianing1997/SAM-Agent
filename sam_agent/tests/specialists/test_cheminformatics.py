import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sam_agent.specialists.cheminformatics import (
    CheminformaticsAgent,
    CheminformaticsSettings,
)


class _PubChem:
    def lookup_name(self, name):
        return {
            "cid": 241,
            "canonical_smiles": "C1=CC=CC=C1",
            "isomeric_smiles": "C1=CC=CC=C1",
            "iupac_name": "benzene",
            "inchikey": "UHOVQNZJYSORNB-UHFFFAOYSA-N",
            "molecular_formula": "C6H6",
        }

    def lookup_smiles(self, smiles):
        return self.lookup_name("benzene")


class CheminformaticsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.settings = CheminformaticsSettings(
            runtime_dir=Path(self.temporary.name),
            http_timeout=1,
            molport_api_key=None,
        )

    def tearDown(self):
        self.temporary.cleanup()

    def test_standardization_is_local_and_explicit(self):
        result = CheminformaticsAgent(self.settings).standardize(["[Na+].O=C([O-])C"])
        self.assertEqual(result.status, "complete")
        self.assertEqual(result.records[0]["standardized_smiles"], "CC(=O)O")

    def test_pubchem_identity_and_conversion(self):
        agent = CheminformaticsAgent(self.settings, pubchem=_PubChem())
        identity = agent.identity_records(["benzene"])
        converted = agent.name_to_smiles(["benzene"])
        named = agent.smiles_to_name(["c1ccccc1"])
        self.assertEqual(identity.records[0]["source"], "PubChem")
        self.assertEqual(converted.records[0]["smiles"], "C1=CC=CC=C1")
        self.assertEqual(named.records[0]["iupac_name"], "benzene")

    def test_molecule_visualization_creates_svg(self):
        result = CheminformaticsAgent(self.settings).molecule_visualization(
            ["c1ccccc1", "C[C@H](O)C(=O)O"], ["A", "C"]
        )
        self.assertEqual(result.status, "complete")
        self.assertTrue(Path(result.records[0]["svg_path"]).is_file())
        svg = Path(result.records[0]["svg_path"]).read_text(encoding="utf-8")
        self.assertIn(">A</text>", svg)
        self.assertIn(">C</text>", svg)
        self.assertEqual(
            result.records[0]["molecules"][1]["chiral_centers"][0]["cip"],
            "S",
        )

    def test_route_visualization_creates_svg(self):
        result = CheminformaticsAgent(self.settings).route_visualization(
            "CCO.O>>CCOC"
        )
        self.assertEqual(result.status, "complete")
        self.assertTrue(Path(result.records[0]["svg_path"]).is_file())
        self.assertEqual(result.records[0]["step_label"], "Step 1")
        self.assertIn(
            ">Step 1</text>",
            Path(result.records[0]["svg_path"]).read_text(encoding="utf-8"),
        )

    def test_route_visualization_creates_ordered_multistep_svgs(self):
        result = CheminformaticsAgent(self.settings).route_visualization(
            "c1ccccc1.CCP(=O)(OC)OC>>COP(=O)(OC)CCc1ccccc1|"
            "COP(=O)(OC)CCc1ccccc1.O>>O=P(O)(O)CCc1ccccc1"
        )
        self.assertEqual(result.status, "complete")
        self.assertEqual(len(result.records), 2)
        self.assertEqual(
            [record["step_label"] for record in result.records],
            ["Step 1", "Step 2"],
        )
        for record in result.records:
            path = Path(record["svg_path"])
            self.assertTrue(path.is_file())
            self.assertIn(
                f'>{record["step_label"]}</text>',
                path.read_text(encoding="utf-8"),
            )

    def test_supplier_lookup_requires_live_api_key(self):
        result = CheminformaticsAgent(self.settings).supplier_lookup(["c1ccccc1"])
        self.assertEqual(result.status, "unavailable")
        self.assertIn("MOLPORT_API_KEY", result.message)


if __name__ == "__main__":
    unittest.main()
