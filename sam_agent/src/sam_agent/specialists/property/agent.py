"""SAM-specific HOMO, LUMO and dipole-moment specialist."""

from __future__ import annotations

from rdkit import Chem

from ...contracts import ToolResult
from .predictor import UniMolEnsemblePredictor
from .settings import PropertySettings


UNITS = {"HOMO": "eV", "LUMO": "eV", "DM": "D"}


class PropertyAgent:
    def __init__(
        self,
        settings: PropertySettings | None = None,
        *,
        predictor=None,
    ):
        self.settings = settings or PropertySettings.from_env()
        self._predictor = predictor or UniMolEnsemblePredictor(self.settings)

    def __call__(
        self,
        smiles: list[str],
        properties: list[str],
        output_format: str = "records",
        labels: list[str] | None = None,
    ) -> ToolResult:
        capability = "predict_properties"
        valid_smiles, valid_indices, invalid = [], [], []
        for index, value in enumerate(smiles):
            molecule = Chem.MolFromSmiles(value)
            if molecule is None:
                invalid.append(
                    {
                        "input_index": index,
                        "smiles": value,
                        "label": labels[index] if labels else None,
                        "reason": "invalid_smiles",
                    }
                )
            else:
                valid_smiles.append(Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True))
                valid_indices.append(index)
        if not valid_smiles:
            return ToolResult(
                entity="property_agent",
                capability=capability,
                status="error",
                evidence_type="tool_prediction",
                invalid_records=invalid,
                message="No valid SMILES were provided.",
            )

        predictions = {}
        try:
            for property_name in dict.fromkeys(properties):
                predictions[property_name] = self._predictor.predict(
                    property_name, valid_smiles
                )
        except (FileNotFoundError, ModuleNotFoundError, OSError, RuntimeError) as exc:
            return ToolResult(
                entity="property_agent",
                capability=capability,
                status="unavailable",
                evidence_type="tool_prediction",
                invalid_records=invalid,
                message=str(exc),
            )
        except (TypeError, ValueError) as exc:
            return ToolResult(
                entity="property_agent",
                capability=capability,
                status="error",
                evidence_type="tool_prediction",
                invalid_records=invalid,
                message=str(exc),
            )

        records = []
        for local_index, input_index in enumerate(valid_indices):
            record = {
                "input_index": input_index,
                "smiles": smiles[input_index],
                "canonical_smiles": valid_smiles[local_index],
            }
            if labels:
                record["label"] = labels[input_index]
            for property_name in predictions:
                record[property_name] = float(predictions[property_name][local_index])
                record[f"{property_name}_unit"] = UNITS[property_name]
            records.append(record)

        status = "complete" if not invalid else "partial"
        return ToolResult(
            entity="property_agent",
            capability=capability,
            status=status,
            evidence_type="tool_prediction",
            records=records,
            invalid_records=invalid,
            message=None if status == "complete" else f"Predicted {len(records)} molecules.",
            metadata={
                "properties": list(dict.fromkeys(properties)),
                "output_format": output_format,
                "ensemble_folds": 5,
            },
        )
