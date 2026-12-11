# Examples

These minimal examples use the public runtime in `sam_agent/`.

Install the runtime from the repository root before running them:

```bash
pip install -e ./sam_agent
```

## Direct specialist call

`run_specialist.py` reads one structured request from `example_tasks.jsonl` and invokes the named specialist. The included example standardizes two equivalent SMILES strings:

```bash
python examples/run_specialist.py --task-id standardize_smiles
```

Additional specialist examples can use the same JSONL fields:

```json
{"example_id":"my_task","mode":"specialist","specialist":"property_agent","request":{"smiles":["c1ccccc1"],"properties":["HOMO","LUMO"]}}
```

## Full SAM-Agent call

`run_sam_agent.py` constructs the coordinator with all six specialists and two auxiliary tools:

```bash
python examples/run_sam_agent.py --task-id predict_properties
```

The script prints the final answer and a compact list of tool names and statuses.
