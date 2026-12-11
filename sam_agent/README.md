# SAM-Agent runtime

This directory contains the SAM-Agent coordinator, six scientific specialists and two auxiliary tools. Large model and data assets are distributed separately through Zenodo.

## Installation

Python 3.10 or later is required.

```bash
pip install -e ./sam_agent
```

## External assets

Set the variables required by the components you use:

| Variable | Asset directory |
| --- | --- |
| `SAM_GENERATION_ZENODO_DIR` | `molecular-generation-model` |
| `SAM_PROPERTY_ZENODO_DIR` | `molecular-property-predictor` |
| `SAM_DEVICE_ZENODO_DIR` | `device-performance-evaluator` |
| `SAM_RAG_ZENODO_DIR` | `sam-agent-rag-resources` |
| `SAM_SYNTHESIS_ASSET_DIR` | extracted RetroStar `retro_data` directory |

RetroStar data and model files are not redistributed. Download `retro_data.zip` from the [original RetroStar project](https://www.dropbox.com/s/ar9cupb18hv96gj/retro_data.zip?dl=0) and set `SAM_SYNTHESIS_ASSET_DIR` to the extracted directory.

## Usage

See [examples](../examples/README.md) for minimal specialist and full SAM-Agent examples.
