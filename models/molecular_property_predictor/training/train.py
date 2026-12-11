"""Train a five-fold Uni-Mol molecular property predictor from a frozen config."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--backbone-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def main():
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    os.environ["UNIMOL_WEIGHT_DIR"] = str(args.backbone_dir.resolve())
    from unimol_tools import MolTrain

    use_cuda = args.device != "cpu"
    if args.device == "cuda":
        use_cuda = True
    trainer = MolTrain(
        task=config["task"],
        data_type=config["data_type"],
        epochs=int(config["epochs"]),
        learning_rate=float(config["learning_rate"]),
        batch_size=int(config["batch_size"]),
        early_stopping=int(config["patience"]),
        metrics=config["metrics"],
        split=config["split"],
        split_group_col=config["split_group_col"],
        kfold=int(config["kfold"]),
        save_path=str(args.output_dir),
        remove_hs=bool(config["remove_hs"]),
        smiles_col=config["smiles_col"],
        target_col_prefix=config["target_col_prefix"],
        target_anomaly_check="filter" if config.get("anomaly_clean", False) else "none",
        smiles_check="filter" if config.get("smi_strict", False) else "none",
        target_normalize=config["target_normalize"],
        max_norm=float(config["max_norm"]),
        use_cuda=use_cuda,
        use_amp=bool(config["use_amp"]) and use_cuda,
        model_name=config["model_name"],
        seed=int(config["seed"]),
        split_seed=int(config["split_seed"]),
        warmup_ratio=float(config["warmup_ratio"]),
        dropout=0,
    )
    trainer.fit(str(args.data))


if __name__ == "__main__":
    main()
