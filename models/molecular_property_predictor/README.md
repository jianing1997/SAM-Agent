# Molecular property predictor

This directory contains the training, inference, evaluation and interpretability code for the HOMO-energy, LUMO-energy and dipole-moment predictors. Training data, pretrained backbones, fine-tuned checkpoints, scalers and result tables are distributed separately in the `molecular-property-predictor` Zenodo package.

## Contents

- `unimol_tools/`: Uni-Mol regression runtime.
- `data_preparation/`: training-table preparation.
- `training/`: five-fold fine-tuning.
- `inference/`: ensemble prediction.
- `evaluation/`, `analysis/` and `interpretability/`: metrics, summaries and atom attention.

## Required files

```text
training_data/frontier_orbital/training_pool.csv
training_data/dipole_moment/training_data.csv
model_weights/unimol_backbone/
model_weights/fine_tuned/homo/
model_weights/fine_tuned/lumo/
model_weights/fine_tuned/dipole_moment/
results/
```

## Data preparation

```bash
python data_preparation/prepare_frontier_target.py \
  --input /path/to/training_data/frontier_orbital/training_pool.csv \
  --target HOMO --output outputs/homo_training.csv
```

Use `--target LUMO` to prepare the LUMO table.

## Training

```bash
python training/train.py \
  --data outputs/homo_training.csv \
  --config /path/to/model_weights/fine_tuned/homo/config.yaml \
  --backbone-dir /path/to/model_weights/unimol_backbone \
  --output-dir outputs/homo
```

## Inference

The input CSV must contain a `SMILES` column.

```bash
python inference/predict.py \
  --input molecules.csv \
  --weights-dir /path/to/model_weights/fine_tuned \
  --backbone-dir /path/to/model_weights/unimol_backbone \
  --properties HOMO LUMO DM \
  --output outputs/property_predictions.csv
```

HOMO and LUMO are reported in electronvolts and dipole moment in debye.

## Evaluation

```bash
python evaluation/calculate_metrics.py \
  --predictions /path/to/results/cross_validation/homo_predictions.csv \
  --reference-column reference_value \
  --prediction-column predicted_value \
  --fold-column fold --target HOMO --unit eV \
  --output outputs/homo_fold_metrics.csv
```

## Atom attention

```bash
python interpretability/gradcam_atom_attention.py \
  --molecules /path/to/results/gradcam_interpretability/molecules.csv \
  --model-dir /path/to/model_weights/fine_tuned/homo \
  --backbone-dir /path/to/model_weights/unimol_backbone \
  --output outputs/atom_attention_scores.csv
```

## Requirements and licence

Python 3.10 or later with PyTorch, pandas, NumPy, SciPy, scikit-learn, joblib, PyYAML, RDKit, tqdm and numba. Uni-Mol licence information is provided in `unimol_tools/LICENSE` and `THIRD_PARTY_NOTICES.md`.
