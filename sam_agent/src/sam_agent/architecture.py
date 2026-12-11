"""Single source of truth for the manuscript's six-plus-two runtime topology."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .contracts import (
    CheminformaticsRequest,
    DeviceRequest,
    GenerationRequest,
    LiteratureRequest,
    PropertyRequest,
    PythonExecutionRequest,
    SynthesisRequest,
    WebSearchRequest,
)


@dataclass(frozen=True)
class EntitySpec:
    name: str
    kind: Literal["specialist", "auxiliary"]
    description: str
    schema: type
    handler: str


SPECIALISTS = (
    EntitySpec("literature_agent", "specialist", "Local-PDF extraction and local SAM knowledge retrieval.", LiteratureRequest, "literature"),
    EntitySpec("generation_agent", "specialist", "Scaffold- and anchoring-group-constrained molecular generation.", GenerationRequest, "generation"),
    EntitySpec("property_agent", "specialist", "SAM-specific HOMO, LUMO and dipole-moment prediction.", PropertyRequest, "property_prediction"),
    EntitySpec("device_agent", "specialist", "Device efficiency-class prediction from molecular and device inputs.", DeviceRequest, "device_evaluation"),
    EntitySpec("synthesis_agent", "specialist", "Retro* retrosynthetic route planning.", SynthesisRequest, "synthesis_planning"),
    EntitySpec(
        "cheminformatics_agent",
        "specialist",
        (
            "Identity, conversion, standardization, visualization and supplier "
            "records. Required inputs by operation: identity_records and "
            "name_to_smiles use names; smiles_to_name, standardize_smiles, "
            "supplier_lookup and molecule_visualization use smiles; "
            "route_visualization uses route_data as reaction SMILES in "
            "reactants>>product form; separate multiple ordered steps with |. "
            "Do not pass a JSON route object."
        ),
        CheminformaticsRequest,
        "cheminformatics",
    ),
)

AUXILIARIES = (
    EntitySpec("web_search", "auxiliary", "Tavily live-web search.", WebSearchRequest, "web_search"),
    EntitySpec("python_executor", "auxiliary", "Python calculation and data transformation.", PythonExecutionRequest, "python_execution"),
)

RUNTIME_ENTITIES = SPECIALISTS + AUXILIARIES
SPECIALIST_NAMES = tuple(entity.name for entity in SPECIALISTS)
AUXILIARY_NAMES = tuple(entity.name for entity in AUXILIARIES)
RUNTIME_NAMES = tuple(entity.name for entity in RUNTIME_ENTITIES)


def validate_entity_names(names) -> None:
    observed = tuple(names)
    if len(observed) != len(set(observed)):
        raise RuntimeError(f"duplicate runtime entities: {observed}")
    if observed != RUNTIME_NAMES:
        raise RuntimeError(f"runtime must be exactly {RUNTIME_NAMES}; observed {observed}")

