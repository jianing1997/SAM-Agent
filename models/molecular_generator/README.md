# Molecular generator

This directory contains the training, inference and evaluation code for the scaffold-conditioned SAM-GPT molecular generator. Training data, checkpoints and result tables are distributed separately in the `molecular-generation-model` Zenodo package.

## Contents

- `sam_gpt/`: tokenizer, model and dataset code.
- `training/`: training and fine-tuning.
- `inference/`: molecular generation.
- `evaluation/`: generator metrics.
- `data_preparation/` and `analysis/`: data validation and result summaries.

## Required files

```text
training_data/pretraining/moses2.csv
training_data/fine_tuning/sam_extended_data_4_tl.csv
training_data/tokenizer/117_tokens_stoi.json
weights/*.pt
```

## Training

```bash
python training/train.py \
  --data /path/to/training_data/fine_tuning/sam_extended_data_4_tl.csv \
  --vocabulary /path/to/training_data/tokenizer/117_tokens_stoi.json \
  --initial-checkpoint /path/to/weights/moses2_bs_256_lr_6e-4.pt \
  --output-checkpoint outputs/sam_extended_data_transfer_learning.pt \
  --metrics-output outputs/training_validation_loss.csv \
  --model-id sam_extended_transfer_learning \
  --dataset-id sam_extended \
  --initialization transfer_learning \
  --epochs 50 --batch-size 64 --learning-rate 6e-4
```

## Generation

The scaffold CSV must contain `scaffold_id` and `scaffold_smiles`.

```bash
python inference/generate.py \
  --checkpoint /path/to/weights/sam_extended_data_transfer_learning_2.pt \
  --vocabulary /path/to/training_data/tokenizer/117_tokens_stoi.json \
  --scaffolds scaffolds.csv \
  --anchor-smiles 'O=P(O)(O)' \
  --attempts 100 --batch-size 100 --seed 11 \
  --temperature 1.0 --top-k 10 --max-new-tokens 100 \
  --output outputs/generated.csv
```

## Evaluation

```bash
python evaluation/calculate_metrics.py \
  --generated outputs/generated.csv \
  --training-data /path/to/training_data/fine_tuning/sam_extended_data_4_tl.csv \
  --group-columns scaffold_id \
  --output outputs/metrics.csv
```

## Requirements

Python 3.10 or later, PyTorch, pandas, NumPy and RDKit.

## Licence

Project code follows the repository-level MIT License. Third-party notices are provided in `THIRD_PARTY_NOTICES.md` and `licenses/`.
