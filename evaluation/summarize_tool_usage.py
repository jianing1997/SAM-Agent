#!/usr/bin/env python3
"""Summarize tool calls in the released SAM-Agent response records."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


ROUNDS = ("round_01", "round_02", "round_03")
CONFIGURATIONS = {
    "llm_only": "LLM",
    "single_agent": "K1+A2",
    "sam_agent": "K6+A2",
}
STATUS_CATEGORIES = ("complete", "partial", "unavailable", "error", "unknown")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize tool names and statuses without copying tool inputs or outputs."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Path to the sam-agent-evaluation Zenodo directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory in which the three summary CSV files will be written.",
    )
    return parser.parse_args()


def load_task_ids(path: Path) -> set[str]:
    task_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            task_id = json.loads(line).get("task_id")
            if not isinstance(task_id, str) or not task_id:
                raise ValueError(f"Missing task_id at {path}:{line_number}")
            if task_id in task_ids:
                raise ValueError(f"Duplicate task_id {task_id!r}")
            task_ids.add(task_id)
    if len(task_ids) != 100:
        raise ValueError(f"Expected 100 tasks, found {len(task_ids)}")
    return task_ids


def one_json_file(directory: Path) -> Path:
    files = sorted(directory.glob("*.json"))
    if len(files) != 1:
        raise ValueError(f"Expected one JSON file in {directory}, found {len(files)}")
    return files[0]


def normalize_status(value: object) -> str:
    status = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if status in {"complete", "completed", "success", "succeeded", "ok"}:
        return "complete"
    if status in {"partial", "partially_complete", "incomplete"}:
        return "partial"
    if status in {"unavailable", "not_available", "not_found", "unsupported"}:
        return "unavailable"
    if status in {"error", "failed", "failure", "exception", "invalid_input"}:
        return "error"
    return "unknown"


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_row(round_name: str, configuration: str, condition: str, data: dict) -> dict:
    status_counts = data["status_counts"]
    response_count = data["response_count"]
    return {
        "round": round_name,
        "configuration": configuration,
        "condition": condition,
        "response_count": response_count,
        "responses_with_tool_calls": data["responses_with_tool_calls"],
        "tool_call_count": data["tool_call_count"],
        "complete_tool_call_count": status_counts["complete"],
        "partial_tool_call_count": status_counts["partial"],
        "unavailable_tool_call_count": status_counts["unavailable"],
        "error_tool_call_count": status_counts["error"],
        "unknown_status_tool_call_count": status_counts["unknown"],
        "mean_tool_calls_per_response": round(
            data["tool_call_count"] / response_count, 6
        ),
    }


def main() -> None:
    args = parse_args()
    dataset = args.dataset.resolve()
    task_ids = load_task_ids(dataset / "tasks" / "tasks.jsonl")
    responses_root = dataset / "responses"
    by_run: dict[tuple[str, str], dict] = {}
    by_tool: dict[tuple[str, str, str], Counter] = defaultdict(Counter)

    for round_name in ROUNDS:
        for configuration, condition in CONFIGURATIONS.items():
            directory = responses_root / round_name / configuration
            found_ids = {path.name for path in directory.iterdir() if path.is_dir()}
            if found_ids != task_ids:
                missing = sorted(task_ids - found_ids)
                extra = sorted(found_ids - task_ids)
                raise ValueError(
                    f"Response task mismatch for {round_name}/{configuration}; "
                    f"missing={missing}, extra={extra}"
                )
            data = {
                "response_count": 0,
                "responses_with_tool_calls": 0,
                "tool_call_count": 0,
                "status_counts": Counter(),
            }
            for task_id in sorted(task_ids):
                path = one_json_file(directory / task_id)
                with path.open("r", encoding="utf-8") as handle:
                    response = json.load(handle)
                if response.get("task_id") != task_id:
                    raise ValueError(f"Response task_id mismatch: {path}")
                if response.get("condition") != condition:
                    raise ValueError(f"Response condition mismatch: {path}")
                events = response.get("tool_events")
                if not isinstance(events, list):
                    raise ValueError(f"tool_events must be a list: {path}")
                data["response_count"] += 1
                data["responses_with_tool_calls"] += bool(events)
                data["tool_call_count"] += len(events)
                for event in events:
                    if not isinstance(event, dict):
                        raise ValueError(f"Tool event must be an object: {path}")
                    tool = event.get("tool")
                    if not isinstance(tool, str) or not tool.strip():
                        raise ValueError(f"Tool event lacks a tool name: {path}")
                    tool = tool.strip()
                    status = normalize_status(event.get("status"))
                    data["status_counts"][status] += 1
                    by_tool[(round_name, configuration, tool)]["call_count"] += 1
                    by_tool[(round_name, configuration, tool)][status] += 1
            if data["response_count"] != 100:
                raise ValueError(
                    f"Expected 100 responses for {round_name}/{configuration}, "
                    f"found {data['response_count']}"
                )
            if configuration == "llm_only" and data["tool_call_count"] != 0:
                raise ValueError(f"LLM-only run contains tool calls: {round_name}")
            by_run[(round_name, configuration)] = data

    run_rows = [
        run_row(round_name, configuration, CONFIGURATIONS[configuration], by_run[(round_name, configuration)])
        for round_name in ROUNDS
        for configuration in CONFIGURATIONS
    ]

    configuration_rows: list[dict] = []
    for configuration, condition in CONFIGURATIONS.items():
        rows = [row for row in run_rows if row["configuration"] == configuration]
        calls = [row["tool_call_count"] for row in rows]
        configuration_rows.append(
            {
                "configuration": configuration,
                "condition": condition,
                "round_count": len(rows),
                "response_count": sum(row["response_count"] for row in rows),
                "responses_with_tool_calls": sum(
                    row["responses_with_tool_calls"] for row in rows
                ),
                "tool_call_count": sum(calls),
                "complete_tool_call_count": sum(
                    row["complete_tool_call_count"] for row in rows
                ),
                "partial_tool_call_count": sum(
                    row["partial_tool_call_count"] for row in rows
                ),
                "unavailable_tool_call_count": sum(
                    row["unavailable_tool_call_count"] for row in rows
                ),
                "error_tool_call_count": sum(
                    row["error_tool_call_count"] for row in rows
                ),
                "unknown_status_tool_call_count": sum(
                    row["unknown_status_tool_call_count"] for row in rows
                ),
                "mean_tool_calls_per_response": round(sum(calls) / 300, 6),
                "round_mean_tool_call_count": round(statistics.fmean(calls), 6),
                "round_sample_sd_tool_call_count": round(statistics.stdev(calls), 6),
            }
        )

    tool_rows: list[dict] = []
    for round_name, configuration, tool in sorted(by_tool):
        counts = by_tool[(round_name, configuration, tool)]
        tool_rows.append(
            {
                "round": round_name,
                "configuration": configuration,
                "condition": CONFIGURATIONS[configuration],
                "tool": tool,
                "call_count": counts["call_count"],
                "complete_count": counts["complete"],
                "partial_count": counts["partial"],
                "unavailable_count": counts["unavailable"],
                "error_count": counts["error"],
                "unknown_status_count": counts["unknown"],
            }
        )

    output = args.output_dir.resolve()
    write_csv(output / "tool_usage_by_run.csv", list(run_rows[0]), run_rows)
    write_csv(
        output / "tool_usage_by_configuration.csv",
        list(configuration_rows[0]),
        configuration_rows,
    )
    if tool_rows:
        write_csv(output / "tool_usage_by_tool.csv", list(tool_rows[0]), tool_rows)
    else:
        write_csv(
            output / "tool_usage_by_tool.csv",
            [
                "round",
                "configuration",
                "condition",
                "tool",
                "call_count",
                "complete_count",
                "partial_count",
                "unavailable_count",
                "error_count",
                "unknown_status_count",
            ],
            [],
        )
    print(
        f"Validated 900 responses and summarized "
        f"{sum(row['tool_call_count'] for row in run_rows)} tool calls. "
        f"Wrote three CSV files to {output}"
    )


if __name__ == "__main__":
    main()
