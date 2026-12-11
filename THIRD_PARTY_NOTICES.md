# Third-party notices

The repository-level MIT License applies to code authored for this project. The following embedded or adapted sources retain their upstream copyrights and licences.

| Project | Source retained or adapted in this repository | Licence |
| --- | --- | --- |
| [MolGPT](https://github.com/devalab/molgpt) | SAM-GPT model architecture and sampling lineage in `models/molecular_generator/sam_gpt/` and the runtime generation specialist | MIT, copyright Viraj Bagal |
| [minGPT](https://github.com/karpathy/minGPT) | Transformer implementation on which the MolGPT model code was based | MIT, copyright Andrej Karpathy |
| [Uni-Mol](https://github.com/deepmodeling/Uni-Mol) | `models/molecular_property_predictor/unimol_tools/` and `sam_agent/src/sam_agent/specialists/property/unimol/` | MIT, copyright DP Technology |
| [Hugging Face Transformers](https://github.com/huggingface/transformers) | Linear warm-up schedule retained in the Uni-Mol-derived trainer | Apache License 2.0, copyright the Hugging Face team |
| [Open Graph Benchmark](https://github.com/snap-stanford/ogb) | Atom and bond feature conventions retained in the Uni-Mol-derived conformer code | MIT, copyright OGB Team |
| [fairseq](https://github.com/facebookresearch/fairseq) | Dictionary implementation retained in the Uni-Mol-derived source | MIT, copyright Facebook, Inc. and its affiliates |
| [RetroStar](https://github.com/binghong-ml/retro_star) | Retrosynthetic search implementation under `sam_agent/src/sam_agent/specialists/synthesis/retro_star/` | MIT, copyright Binghong Chen, Chengtao Li, Hanjun Dai and Le Song |
| [RDChiral](https://github.com/connorcoley/rdchiral) | Reaction handling under `sam_agent/src/sam_agent/specialists/synthesis/rdchiral/` | MIT, copyright Connor Coley |

The corresponding licence texts are retained in [`licenses/`](licenses/), [`models/molecular_property_predictor/unimol_tools/LICENSE`](models/molecular_property_predictor/unimol_tools/LICENSE) and [`sam_agent/licenses/`](sam_agent/licenses/). Source-level copyright and attribution comments are retained where present.

The RetroStar building-block table, reaction-template table and pretrained model files are not redistributed in this repository or its companion packages. Users obtain the original `retro_data` archive directly from the source linked in `sam_agent/README.md`.

Model weights, training datasets and literature resources are distributed separately and retain the provenance and terms stated in their companion packages. Separately installed Python dependencies are governed by their own licences.
