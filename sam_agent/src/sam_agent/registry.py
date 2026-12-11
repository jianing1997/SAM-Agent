"""Build the eight coordinator-visible StructuredTool instances."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from langchain_core.tools import StructuredTool

from .architecture import RUNTIME_ENTITIES, validate_entity_names


TOOL_INPUT_VALIDATION_PREFIX = "TOOL_INPUT_VALIDATION_ERROR: "


def validation_error_observation(error) -> str:
    return TOOL_INPUT_VALIDATION_PREFIX + str(error)


@dataclass
class RuntimeHandlers:
    literature: Callable
    generation: Callable
    property_prediction: Callable
    device_evaluation: Callable
    synthesis_planning: Callable
    cheminformatics: Callable
    web_search: Callable
    python_execution: Callable


def build_runtime_handlers() -> RuntimeHandlers:
    from .auxiliaries.python_executor import PythonExecutor
    from .auxiliaries.web_search import WebSearch
    from .specialists.cheminformatics import CheminformaticsAgent
    from .specialists.device import DeviceAgent
    from .specialists.generation import GenerationAgent
    from .specialists.literature import LiteratureAgent
    from .specialists.property import PropertyAgent
    from .specialists.synthesis import SynthesisAgent

    return RuntimeHandlers(
        literature=LiteratureAgent(),
        generation=GenerationAgent(),
        property_prediction=PropertyAgent(),
        device_evaluation=DeviceAgent(),
        synthesis_planning=SynthesisAgent(),
        cheminformatics=CheminformaticsAgent(),
        web_search=WebSearch(),
        python_execution=PythonExecutor(),
    )


def build_runtime_tools(handlers: RuntimeHandlers | None = None) -> list[StructuredTool]:
    handlers = handlers or build_runtime_handlers()
    tools = [
        StructuredTool(
            name=entity.name,
            description=entity.description,
            args_schema=entity.schema,
            func=getattr(handlers, entity.handler),
            handle_validation_error=validation_error_observation,
        )
        for entity in RUNTIME_ENTITIES
    ]
    validate_entity_names(tool.name for tool in tools)
    return tools

