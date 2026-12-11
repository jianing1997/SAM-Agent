"""Structured input and output contracts for the six specialists and two auxiliaries."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class ToolResult(BaseModel):
    entity: str
    capability: str
    status: Literal["complete", "partial", "unavailable", "error"]
    evidence_type: Literal[
        "tool_prediction",
        "retrieved_claim",
        "supplier_snapshot",
        "database_record",
        "computed_result",
        "unknown",
    ]
    records: list[dict[str, Any]] = Field(default_factory=list)
    invalid_records: list[dict[str, Any]] = Field(default_factory=list)
    message: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class LiteratureRequest(BaseModel):
    operation: Literal["extract_local_pdf", "retrieve_local_knowledge"]
    path: str | None = None
    query: str | None = None
    top_k: int = Field(default=5, ge=1, le=10)

    @model_validator(mode="after")
    def validate_operation(self):
        if self.operation == "extract_local_pdf" and not self.path:
            raise ValueError("path is required for extract_local_pdf")
        if self.operation == "retrieve_local_knowledge" and not self.query:
            raise ValueError("query is required for retrieve_local_knowledge")
        return self


class GenerationRequest(BaseModel):
    count: int = Field(ge=1, le=100)
    scaffold_smiles: list[str] = Field(min_length=1)
    anchoring_group_smiles: str = "O=P(O)(O)"


class PropertyRequest(BaseModel):
    smiles: list[str] = Field(min_length=1)
    properties: list[Literal["HOMO", "LUMO", "DM"]] = Field(min_length=1)
    output_format: Literal["records", "table"] = "records"
    labels: list[str] | None = None

    @model_validator(mode="after")
    def validate_labels(self):
        if self.labels is not None and len(self.labels) != len(self.smiles):
            raise ValueError("labels and smiles must have the same length")
        return self


class DeviceRequest(BaseModel):
    smiles: list[str] = Field(min_length=1)
    Cs_ratio: float = Field(ge=0, le=1)
    FA_ratio: float = Field(ge=0, le=1)
    Br_ratio: float = Field(ge=0, le=1)
    PVK_Eg: float = Field(ge=1.0, le=2.0)
    substrate: Literal["ITO", "FTO", "NiO", "SnO2", "ZnO", "TiO2"]


class SynthesisRequest(BaseModel):
    target_smiles: str


class CheminformaticsRequest(BaseModel):
    operation: Literal[
        "identity_records",
        "name_to_smiles",
        "smiles_to_name",
        "standardize_smiles",
        "supplier_lookup",
        "molecule_visualization",
        "route_visualization",
    ]
    names: list[str] | None = None
    smiles: list[str] | None = None
    labels: list[str] | None = None
    route_data: str | None = None
    source_context: str | None = None

    @model_validator(mode="after")
    def validate_operation(self):
        if self.operation in {"identity_records", "name_to_smiles"} and not self.names:
            raise ValueError("names is required for this operation")
        if self.operation in {
            "smiles_to_name",
            "standardize_smiles",
            "supplier_lookup",
            "molecule_visualization",
        } and not self.smiles:
            raise ValueError("smiles is required for this operation")
        if self.operation == "route_visualization" and not self.route_data:
            raise ValueError("route_data is required for route_visualization")
        if self.labels is not None and self.smiles is not None and len(self.labels) != len(self.smiles):
            raise ValueError("labels and smiles must have the same length")
        return self


class WebSearchRequest(BaseModel):
    query: str


class PythonExecutionRequest(BaseModel):
    command: str

