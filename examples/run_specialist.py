#!/usr/bin/env python3
"""Run one released specialist directly from a structured example request."""

from __future__ import annotations

import argparse
import json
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
        default="standardize_smiles",
        help="ID of a specialist task in the JSONL file.",
    )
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
    if task.get("mode") != "specialist" or not isinstance(task.get("request"), dict):
        raise ValueError(f"Task {task_id!r} is not a valid specialist request")
    return task


def build_specialist(name: str):
    if name == "literature_agent":
        from sam_agent.specialists.literature import LiteratureAgent

        return LiteratureAgent()
    if name == "generation_agent":
        from sam_agent.specialists.generation import GenerationAgent

        return GenerationAgent()
    if name == "property_agent":
        from sam_agent.specialists.property import PropertyAgent

        return PropertyAgent()
    if name == "device_agent":
        from sam_agent.specialists.device import DeviceAgent

        return DeviceAgent()
    if name == "synthesis_agent":
        from sam_agent.specialists.synthesis import SynthesisAgent

        return SynthesisAgent()
    if name == "cheminformatics_agent":
        from sam_agent.specialists.cheminformatics import CheminformaticsAgent

        return CheminformaticsAgent()
    raise ValueError(f"Unknown specialist: {name!r}")


def main() -> None:
    args = parse_args()
    task = load_task(args.task_file.resolve(), args.task_id)
    specialist_name = task.get("specialist")
    if not isinstance(specialist_name, str):
        raise ValueError(f"Task {args.task_id!r} lacks a specialist name")
    result = build_specialist(specialist_name)(**task["request"])
    print(json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
