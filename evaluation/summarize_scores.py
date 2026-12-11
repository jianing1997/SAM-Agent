#!/usr/bin/env python3
"""Recompute the released SAM-Agent evaluation score summaries."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


ROUNDS = ("round_01", "round_02", "round_03")
CONFIGURATIONS = {
    "llm_only": "LLM",
    "single_agent": "K1+A2",
    "sam_agent": "K6+A2",
}
JUDGES = ("claude", "gemini", "gpt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recompute score tables from the released per-judge JSON records."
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
        help="Directory in which the five summary CSV files will be written.",
    )
    return parser.parse_args()


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def load_tasks(path: Path) -> dict[str, dict]:
    tasks: dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            task = json.loads(line)
            task_id = task.get("task_id")
            if not isinstance(task_id, str) or not task_id:
                raise ValueError(f"Missing task_id at {path}:{line_number}")
            if task_id in tasks:
                raise ValueError(f"Duplicate task_id {task_id!r}")
            if task.get("task_group") not in {"single", "integrated", "auxiliary"}:
                raise ValueError(f"Invalid task_group for {task_id}")
            tasks[task_id] = task
    if len(tasks) != 100:
        raise ValueError(f"Expected 100 tasks, found {len(tasks)}")
    return tasks


def finite_score(value: object, label: str) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid score for {label}: {value!r}") from exc
    if not math.isfinite(score) or not 0 <= score <= 100:
        raise ValueError(f"Score outside 0-100 for {label}: {score}")
    return score


def check_awards(record: dict, path: Path) -> dict[str, float]:
    awards: dict[str, float] = {}
    items = record.get("items")
    if not isinstance(items, list):
        raise ValueError(f"items must be a list: {path}")
    for item in items:
        item_id = item.get("item_id")
        checks = item.get("checks")
        if not isinstance(item_id, str) or not isinstance(checks, list):
            raise ValueError(f"Invalid item/check structure: {path}")
        for check in checks:
            check_id = check.get("check_id")
            if not isinstance(check_id, str):
                raise ValueError(f"Missing check_id: {path}")
            key = f"{item_id}.{check_id}"
            if key in awards:
                raise ValueError(f"Duplicate check {key}: {path}")
            award = float(check.get("awarded"))
            if not math.isfinite(award):
                raise ValueError(f"Non-finite award for {key}: {path}")
            awards[key] = award
    return awards


def one_json_file(directory: Path) -> Path:
    files = sorted(directory.glob("*.json"))
    if len(files) != 1:
        raise ValueError(f"Expected one JSON file in {directory}, found {len(files)}")
    return files[0]


def write_csv(
    path: Path,
    fieldnames: list[str],
    rows: list[dict],
    quoting: int = csv.QUOTE_MINIMAL,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, quoting=quoting)
        writer.writeheader()
        writer.writerows(rows)


def rounded(value: float) -> float:
    return round(value, 6)


def compact_number(value: float) -> int | float:
    return int(value) if value.is_integer() else value


def main() -> None:
    args = parse_args()
    dataset = args.dataset.resolve()
    tasks = load_tasks(dataset / "tasks" / "tasks.jsonl")
    score_root = dataset / "score"
    response_root = dataset / "responses"

    judge_rows: list[dict] = []
    response_rows: list[dict] = []
    disagreement_rows: list[dict] = []
    round_rows: list[dict] = []

    for round_name in ROUNDS:
        for configuration, condition in CONFIGURATIONS.items():
            response_dir = response_root / round_name / configuration
            response_task_dirs = {p.name for p in response_dir.iterdir() if p.is_dir()}
            if response_task_dirs != set(tasks):
                missing = sorted(set(tasks) - response_task_dirs)
                extra = sorted(response_task_dirs - set(tasks))
                raise ValueError(
                    f"Response task mismatch for {round_name}/{configuration}; "
                    f"missing={missing}, extra={extra}"
                )

            run_response_rows: list[dict] = []
            judge_totals: dict[str, list[float]] = {judge: [] for judge in JUDGES}
            for judge in JUDGES:
                judge_dir = score_root / round_name / configuration / judge
                score_task_dirs = {p.name for p in judge_dir.iterdir() if p.is_dir()}
                if score_task_dirs != set(tasks):
                    missing = sorted(set(tasks) - score_task_dirs)
                    extra = sorted(score_task_dirs - set(tasks))
                    raise ValueError(
                        f"Score task mismatch for {round_name}/{configuration}/{judge}; "
                        f"missing={missing}, extra={extra}"
                    )
            for task_id, task in tasks.items():
                response_path = one_json_file(response_dir / task_id)
                response = read_json(response_path)
                if response.get("task_id") != task_id:
                    raise ValueError(f"Response task_id mismatch: {response_path}")
                if response.get("condition") != condition:
                    raise ValueError(f"Response condition mismatch: {response_path}")

                scores: dict[str, float] = {}
                awards_by_judge: dict[str, dict[str, float]] = {}
                for judge in JUDGES:
                    score_path = one_json_file(
                        score_root / round_name / configuration / judge / task_id
                    )
                    record = read_json(score_path)
                    if record.get("task_id") != task_id:
                        raise ValueError(f"Score task_id mismatch: {score_path}")
                    if record.get("condition") != condition:
                        raise ValueError(f"Score condition mismatch: {score_path}")
                    if record.get("judge") != judge:
                        raise ValueError(f"Judge mismatch: {score_path}")
                    score = finite_score(record.get("total"), str(score_path))
                    scores[judge] = score
                    judge_totals[judge].append(score)
                    awards_by_judge[judge] = check_awards(record, score_path)
                    judge_rows.append(
                        {
                            "task_id": task_id,
                            "task_group": task["task_group"],
                            "difficulty": task.get("difficulty", ""),
                            "round": round_name,
                            "configuration": configuration,
                            "condition": condition,
                            "judge": judge,
                            "judge_model": record.get("judge_model", ""),
                            "total_score": compact_number(score),
                            "relative_path": score_path.relative_to(dataset).as_posix(),
                        }
                    )

                check_sets = [set(awards_by_judge[judge]) for judge in JUDGES]
                if not all(check_set == check_sets[0] for check_set in check_sets[1:]):
                    raise ValueError(
                        f"Judges used different checks for {round_name}/{configuration}/{task_id}"
                    )
                disagreement_count = sum(
                    max(awards_by_judge[judge][key] for judge in JUDGES)
                    > min(awards_by_judge[judge][key] for judge in JUDGES)
                    for key in check_sets[0]
                )
                values = [scores[judge] for judge in JUDGES]
                mean_score = statistics.fmean(values)
                minimum = min(values)
                maximum = max(values)
                row = {
                    "task_id": task_id,
                    "task_group": task["task_group"],
                    "difficulty": task.get("difficulty", ""),
                    "round": round_name,
                    "configuration": configuration,
                    "condition": condition,
                    "claude_score": scores["claude"],
                    "gemini_score": scores["gemini"],
                    "gpt_score": scores["gpt"],
                    "mean_score": rounded(mean_score),
                    "minimum_score": minimum,
                    "maximum_score": maximum,
                    "judge_range": rounded(maximum - minimum),
                    "disagreement_check_count": disagreement_count,
                }
                response_rows.append(row)
                run_response_rows.append({**row, "_mean_unrounded": mean_score})
                disagreement_rows.append(
                    {
                        "task_id": task_id,
                        "round": round_name,
                        "configuration": configuration,
                        "claude_score": scores["claude"],
                        "gemini_score": scores["gemini"],
                        "gpt_score": scores["gpt"],
                        "judge_range": rounded(maximum - minimum),
                        "has_total_disagreement": maximum > minimum,
                        "disagreement_check_count": disagreement_count,
                    }
                )

            def group_mean(group: str) -> float:
                selected = [
                    row["_mean_unrounded"]
                    for row in run_response_rows
                    if (
                        row["task_group"] == "integrated"
                        if group == "integrated"
                        else row["task_group"] != "integrated"
                    )
                ]
                if not selected:
                    raise ValueError(f"No {group} tasks found")
                return statistics.fmean(selected)

            round_rows.append(
                {
                    "round": round_name,
                    "configuration": configuration,
                    "condition": condition,
                    "task_count": len(run_response_rows),
                    "judge_count": len(JUDGES),
                    "overall_mean": rounded(
                        statistics.fmean(row["_mean_unrounded"] for row in run_response_rows)
                    ),
                    "single_task_mean": rounded(group_mean("single")),
                    "integrated_task_mean": rounded(group_mean("integrated")),
                    "claude_mean": rounded(statistics.fmean(judge_totals["claude"])),
                    "gemini_mean": rounded(statistics.fmean(judge_totals["gemini"])),
                    "gpt_mean": rounded(statistics.fmean(judge_totals["gpt"])),
                }
            )

    configuration_rows: list[dict] = []
    for configuration, condition in CONFIGURATIONS.items():
        selected = [row for row in round_rows if row["configuration"] == configuration]
        if len(selected) != len(ROUNDS):
            raise ValueError(f"Expected three rounds for {configuration}")

        def mean_sd(field: str) -> tuple[float, float]:
            values = [float(row[field]) for row in selected]
            return rounded(statistics.fmean(values)), rounded(statistics.stdev(values))

        overall_mean, overall_sd = mean_sd("overall_mean")
        single_mean, single_sd = mean_sd("single_task_mean")
        integrated_mean, integrated_sd = mean_sd("integrated_task_mean")
        configuration_rows.append(
            {
                "configuration": configuration,
                "condition": condition,
                "round_count": len(selected),
                "overall_mean": overall_mean,
                "overall_sample_sd": overall_sd,
                "single_task_mean": single_mean,
                "single_task_sample_sd": single_sd,
                "integrated_task_mean": integrated_mean,
                "integrated_task_sample_sd": integrated_sd,
            }
        )

    round_order = {name: index for index, name in enumerate(ROUNDS)}
    configuration_order = {
        name: index for index, name in enumerate(CONFIGURATIONS)
    }
    judge_order = {name: index for index, name in enumerate(JUDGES)}
    judge_rows.sort(
        key=lambda row: (
            round_order[row["round"]],
            configuration_order[row["configuration"]],
            judge_order[row["judge"]],
            row["task_id"],
        )
    )

    output = args.output_dir.resolve()
    write_csv(
        output / "judge_scores.csv",
        list(judge_rows[0]),
        judge_rows,
        quoting=csv.QUOTE_ALL,
    )
    write_csv(output / "response_scores.csv", list(response_rows[0]), response_rows)
    write_csv(
        output / "judge_disagreements.csv",
        list(disagreement_rows[0]),
        disagreement_rows,
    )
    write_csv(output / "round_summary.csv", list(round_rows[0]), round_rows)
    write_csv(
        output / "configuration_summary.csv",
        list(configuration_rows[0]),
        configuration_rows,
    )
    print(
        f"Validated 100 tasks, {len(response_rows)} responses and "
        f"{len(judge_rows)} judge records. Wrote five CSV files to {output}"
    )


if __name__ == "__main__":
    main()
