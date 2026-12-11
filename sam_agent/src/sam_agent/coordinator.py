"""Central LLM coordinator; no benchmark- or keyword-specific workflow routing."""

from __future__ import annotations

from langchain.agents import AgentExecutor, create_structured_chat_agent
from langchain_core.prompts import ChatPromptTemplate

from .architecture import validate_entity_names


SYSTEM_PROMPT = """You are the central SAM-Agent coordinator.

Interpret the complete user request and choose only the specialist agents or auxiliary tools needed for the current evidence. Tool selection is adaptive. Do not follow a fixed tool sequence. Do not infer a workflow from benchmark identifiers or task families. Read every structured observation before choosing the next action, and preserve partial, unavailable and error states in the final answer.

You have access to:
{tools}

Valid action values are Final Answer or {tool_names}. Return one JSON action at a time with action and action_input fields.
"""


def _build_agent_executor(
    llm,
    tools,
    system_prompt: str,
    *,
    verbose: bool = False,
    max_iterations: int = 15,
    max_execution_time: float | None = None,
) -> AgentExecutor:
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("placeholder", "{chat_history}"),
        ("human", "{input}"),
        ("human", "{agent_scratchpad}"),
    ])
    agent = create_structured_chat_agent(llm=llm, tools=tools, prompt=prompt, stop_sequence=False)
    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=verbose,
        return_intermediate_steps=True,
        handle_parsing_errors=True,
        max_iterations=max_iterations,
        max_execution_time=max_execution_time,
    )


def build_coordinator(llm, tools, *, verbose: bool = False) -> AgentExecutor:
    validate_entity_names(tool.name for tool in tools)
    return _build_agent_executor(llm, tools, SYSTEM_PROMPT, verbose=verbose)

