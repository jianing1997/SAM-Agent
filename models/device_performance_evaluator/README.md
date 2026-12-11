# Device performance evaluator

This directory contains the data-preparation, training, inference and evaluation code for the SAM-Agent device-performance evaluator. The dataset, trained ensemble, fitted scalers and result tables are distributed separately in the `device-performance-evaluator` Zenodo package.

## Contents

- `device_evaluator/`: shared feature and sampling functions.
- `data_preparation/`: label and structural-category construction.
- `training/`: ensemble training.
- `inference/`: batch prediction.
- `evaluation/` and `analysis/`: repeated-holdout evaluation and summary generation.

## Required files

```text
training_data/device_performance_dataset.csv
model_weights/trained_models.pkl
model_weights/scaler_dict.pkl
results/repeated_holdout_evaluation/test_predictions_all_repeats.csv
```

## Training

```bash
python training/train_ensemble.py \
  --data /path/to/training_data/device_performance_dataset.csv \
  --models-output outputs/trained_models.pkl \
  --scalers-output outputs/scaler_dict.pkl \
  --metadata-output outputs/training_metadata.json \
  --models 100 --seed 0
```

## Inference

```bash
python inference/predict.py \
  --input devices.csv \
  --models /path/to/model_weights/trained_models.pkl \
  --scalers /path/to/model_weights/scaler_dict.pkl \
  --training-data /path/to/training_data/device_performance_dataset.csv \
  --output outputs/device_predictions.csv
```

## Evaluation

```bash
python evaluation/repeated_holdout.py \
  --data /path/to/training_data/device_performance_dataset.csv \
  --output-dir outputs/repeated_holdout \
  --repeats 200 --seed 0

python analysis/summarize_released_holdouts.py \
  --predictions /path/to/results/repeated_holdout_evaluation/test_predictions_all_repeats.csv \
  --output-dir outputs/released_summary
```

## Requirements

Python 3.10 or later, pandas, NumPy, RDKit and scikit-learn 1.6.1.
