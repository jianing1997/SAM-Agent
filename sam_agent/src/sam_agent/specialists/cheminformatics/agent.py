"""Cheminformatics specialist with explicit, non-agentic operations."""

from __future__ import annotations

import requests

from ...contracts import ToolResult
from .pubchem import PubChemClient
from .settings import CheminformaticsSettings
from .standardization import canonical_smiles, standardize_smiles
from .supplier import MolPortClient
from .visualization import render_molecules, render_route


class CheminformaticsAgent:
    def __init__(
        self,
        settings: CheminformaticsSettings | None = None,
        *,
        pubchem=None,
        molport=None,
    ):
        self.settings = settings or CheminformaticsSettings.from_env()
        self._pubchem = pubchem
        self._molport = molport

    def __call__(
        self,
        operation: str,
        names=None,
        smiles=None,
        labels=None,
        route_data=None,
        source_context=None,
    ) -> ToolResult:
        operations = {
            "identity_records": lambda: self.identity_records(names),
            "name_to_smiles": lambda: self.name_to_smiles(names),
            "smiles_to_name": lambda: self.smiles_to_name(smiles),
            "standardize_smiles": lambda: self.standardize(smiles),
            "supplier_lookup": lambda: self.supplier_lookup(smiles),
            "molecule_visualization": lambda: self.molecule_visualization(smiles, labels),
            "route_visualization": lambda: self.route_visualization(route_data),
        }
        if operation not in operations:
            raise ValueError(f"unsupported cheminformatics operation: {operation}")
        return operations[operation]()

    def _pubchem_client(self):
        if self._pubchem is None:
            self._pubchem = PubChemClient(self.settings.http_timeout)
        return self._pubchem

    @staticmethod
    def _result(capability, evidence_type, records, invalid):
        status = "complete" if not invalid else "partial"
        return ToolResult(
            entity="cheminformatics_agent",
            capability=capability,
            status=status,
            evidence_type=evidence_type,
            records=records,
            invalid_records=invalid,
            message=None if status == "complete" else f"Completed {len(records)} records.",
        )

    def _pubchem_names(self, names, capability, converter):
        records, invalid = [], []
        try:
            for name in names:
                record = self._pubchem_client().lookup_name(name)
                if record is None:
                    invalid.append({"name": name, "reason": "not_found"})
                else:
                    records.append(converter(name, record))
        except (requests.RequestException, OSError) as exc:
            return ToolResult(
                entity="cheminformatics_agent",
                capability=capability,
                status="unavailable",
                evidence_type="database_record",
                records=records,
                invalid_records=invalid,
                message=str(exc),
            )
        return self._result(capability, "database_record", records, invalid)

    def identity_records(self, names):
        return self._pubchem_names(
            names,
            "identity_records",
            lambda name, record: {"query_name": name, **record, "source": "PubChem"},
        )

    def name_to_smiles(self, names):
        return self._pubchem_names(
            names,
            "name_to_smiles",
            lambda name, record: {
                "name": name,
                "smiles": record.get("isomeric_smiles") or record.get("canonical_smiles"),
                "source": "PubChem",
            },
        )

    def smiles_to_name(self, smiles):
        records, invalid = [], []
        try:
            for value in smiles:
                normalized = canonical_smiles(value)
                record = self._pubchem_client().lookup_smiles(normalized)
                if record is None or not record.get("iupac_name"):
                    invalid.append({"smiles": value, "reason": "not_found"})
                else:
                    records.append(
                        {
                            "smiles": value,
                            "canonical_smiles": normalized,
                            "iupac_name": record["iupac_name"],
                            "source": "PubChem",
                        }
                    )
        except (requests.RequestException, OSError) as exc:
            return ToolResult(
                entity="cheminformatics_agent",
                capability="smiles_to_name",
                status="unavailable",
                evidence_type="database_record",
                records=records,
                invalid_records=invalid,
                message=str(exc),
            )
        except ValueError as exc:
            invalid.append({"reason": str(exc)})
        return self._result("smiles_to_name", "database_record", records, invalid)

    def standardize(self, smiles):
        records, invalid = [], []
        for value in smiles:
            try:
                records.append(
                    {"input_smiles": value, "standardized_smiles": standardize_smiles(value)}
                )
            except ValueError as exc:
                invalid.append({"smiles": value, "reason": str(exc)})
        return self._result("standardize_smiles", "computed_result", records, invalid)

    def supplier_lookup(self, smiles):
        if self._molport is None:
            if not self.settings.molport_api_key:
                return ToolResult(
                    entity="cheminformatics_agent",
                    capability="supplier_lookup",
                    status="unavailable",
                    evidence_type="supplier_snapshot",
                    message="MOLPORT_API_KEY is required for live supplier lookup.",
                )
            self._molport = MolPortClient(
                self.settings.molport_api_key, self.settings.http_timeout
            )
        records, invalid = [], []
        try:
            for value in smiles:
                found = self._molport.lookup(value)
                if found:
                    records.extend(found)
                else:
                    invalid.append({"smiles": value, "reason": "not_listed"})
        except ValueError as exc:
            invalid.append({"reason": str(exc)})
        except (requests.RequestException, OSError) as exc:
            return ToolResult(
                entity="cheminformatics_agent",
                capability="supplier_lookup",
                status="unavailable",
                evidence_type="supplier_snapshot",
                records=records,
                invalid_records=invalid,
                message=str(exc),
            )
        return self._result("supplier_lookup", "supplier_snapshot", records, invalid)

    def molecule_visualization(self, smiles, labels):
        artifact, invalid = render_molecules(smiles, labels, self.settings.runtime_dir)
        records = [artifact] if artifact is not None else []
        return self._result("molecule_visualization", "computed_result", records, invalid)

    def route_visualization(self, route_data):
        try:
            records = render_route(route_data, self.settings.runtime_dir)
        except ValueError as exc:
            return ToolResult(
                entity="cheminformatics_agent",
                capability="route_visualization",
                status="error",
                evidence_type="computed_result",
                message=str(exc),
            )
        return self._result("route_visualization", "computed_result", records, [])
