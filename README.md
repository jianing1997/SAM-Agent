# SAM-Agent

SAM-Agent is a modular research system for self-assembled monolayer design and evaluation. This repository contains the source code; model weights, datasets, knowledge resources and evaluation records are distributed separately through Zenodo.

## Repository structure

| Directory | Contents |
| --- | --- |
| [`sam_agent/`](sam_agent/) | SAM-Agent runtime |
| [`models/molecular_generator/`](models/molecular_generator/) | Molecular generator |
| [`models/molecular_property_predictor/`](models/molecular_property_predictor/) | Molecular property predictor |
| [`models/device_performance_evaluator/`](models/device_performance_evaluator/) | Device performance evaluator |
| [`evaluation/`](evaluation/) | Evaluation summary scripts |
| [`examples/`](examples/) | Minimal usage examples |

## Quick start

Python 3.10 or later is required.

```bash
pip install -e ./sam_agent
python examples/run_specialist.py --task-id standardize_smiles
```

See [`examples/README.md`](examples/README.md) for additional examples.

## External assets

Set the variables required by the components you use:

| Variable | Asset directory |
| --- | --- |
| `SAM_GENERATION_ZENODO_DIR` | `molecular-generation-model` |
| `SAM_PROPERTY_ZENODO_DIR` | `molecular-property-predictor` |
| `SAM_DEVICE_ZENODO_DIR` | `device-performance-evaluator` |
| `SAM_RAG_ZENODO_DIR` | `sam-agent-rag-resources` |
| `SAM_SYNTHESIS_ASSET_DIR` | extracted RetroStar `retro_data` directory |

See [`sam_agent/README.md`](sam_agent/README.md) for runtime asset details.

## Data and models

The companion datasets, model weights, knowledge resources and evaluation records are available at [Zenodo](https://doi.org/10.5281/zenodo.25042315).

## Licence

Project-authored source code is released under the [MIT License](LICENSE). Third-party terms are listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
