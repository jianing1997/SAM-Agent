#!/usr/bin/env python3
"""Run one example prompt through the public six-specialist SAM-Agent runtime."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

DEFAULT_TASK_FILE = Path(__file__).with_name("example_tasks.jsonl")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task-file",
        type=Path,
        default=DEFAULT_TASK_FILE,
        help="JSONL file containing example tasks.",
    )
    parser.add_argument(
        "--task-id",
        default="predict_properties",
        help="ID of a sam_agent task in the JSONL file.",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("SAM_COORDINATOR_MODEL"),
        help="OpenAI-compatible chat model (or set SAM_COORDINATOR_MODEL).",
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("OPENAI_BASE_URL"),
        help="Optional OpenAI-compatible API base URL.",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def load_task(path: Path, task_id: str) -> dict:
    matches = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            task = json.loads(line)
            if task.get("example_id") == task_id:
                matches.append(task)
    if len(matches) != 1:
        raise ValueError(
            f"Expected one task with example_id={task_id!r} in {path}, "
            f"found {len(matches)}"
        )
    task = matches[0]
    if task.get("mode") != "sam_agent" or not isinstance(task.get("prompt"), str):
        raise ValueError(f"Task {task_id!r} is not a valid sam_agent prompt")
    return task


def status_from_observation(observation) -> str | None:
    status = getattr(observation, "status", None)
    if status is None and isinstance(observation, dict):
        status = observation.get("status")
    return str(status) if status is not None else None


def main() -> None:
    args = parse_args()
    if not args.model:
        raise SystemExit(
            "Specify --model or set SAM_COORDINATOR_MODEL. "
            "The API credential is read by langchain-openai from the environment."
        )

    from langchain_openai import ChatOpenAI

    from sam_agent.coordinator import build_coordinator
    from sam_agent.registry import build_runtime_tools

    task = load_task(args.task_file.resolve(), args.task_id)
    llm_options = {"model": args.model, "temperature": 0}
    if args.base_url:
        llm_options["base_url"] = args.base_url
    llm = ChatOpenAI(**llm_options)
    coordinator = build_coordinator(
        llm,
        build_runtime_tools(),
        verbose=args.verbose,
    )
    result = coordinator.invoke({"input": task["prompt"]})

    tool_events = []
    for sequence, (action, observation) in enumerate(
        result.get("intermediate_steps", []), 1
    ):
        tool_events.append(
            {
                "sequence": sequence,
                "tool": action.tool,
                "status": status_from_observation(observation),
            }
        )
    print(
        json.dumps(
            {
                "example_id": task["example_id"],
                "final_answer": result.get("output", ""),
                "tool_events": tool_events,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
