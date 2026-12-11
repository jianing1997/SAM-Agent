# Evaluation summary scripts

This directory contains two Python scripts for recomputing summary tables from the released `sam-agent-evaluation` dataset.

## Input

Pass the path to the released dataset:

```text
sam-agent-evaluation/
├── tasks/tasks.jsonl
├── responses/round_01 ... round_03/
└── score/round_01 ... round_03/
```

The dataset contains 100 tasks and three runs for each configuration: `llm_only`, `single_agent` and `sam_agent`. Each response has scores from three judges.

## Score summaries

```bash
python summarize_scores.py \
  --dataset /path/to/sam-agent-evaluation \
  --output-dir outputs/score_summary
```

Outputs:

- `judge_scores.csv`: scores by task, run, configuration and judge.
- `response_scores.csv`: response-level scores and judge comparison.
- `judge_disagreements.csv`: judge disagreement summary.
- `round_summary.csv`: overall, single-task, integrated-task and per-judge results by run.
- `configuration_summary.csv`: means and sample standard deviations across runs.

## Tool-use summaries

```bash
python summarize_tool_usage.py \
  --dataset /path/to/sam-agent-evaluation \
  --output-dir outputs/tool_usage
```

Outputs:

- `tool_usage_by_run.csv`: response and tool-call counts by run and configuration.
- `tool_usage_by_configuration.csv`: tool-use statistics by configuration.
- `tool_usage_by_tool.csv`: call and status counts by tool, run and configuration.
