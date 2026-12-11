"""Train or fine-tune a released SAM-GPT configuration."""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

from sam_gpt import (  # noqa: E402
    GPTConfig,
    ScaffoldConditionedGPT,
    ScaffoldSmilesDataset,
    SmilesTokenizer,
    load_training_table,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--vocabulary", type=Path, required=True)
    parser.add_argument("--output-checkpoint", type=Path, required=True)
    parser.add_argument("--metrics-output", type=Path, required=True)
    parser.add_argument("--initial-checkpoint", type=Path)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--initialization", choices=["from_scratch", "transfer_learning"], required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=6e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--augmentation-probability", type=float, default=0.0)
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(name: str):
    return torch.device("cuda" if name == "auto" and torch.cuda.is_available() else ("cpu" if name == "auto" else name))


def run_epoch(model, loader, device, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    total_loss, batches = 0.0, 0
    for tokens, targets, scaffold in loader:
        tokens, targets, scaffold = tokens.to(device), targets.to(device), scaffold.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        amp_enabled = device.type == "cuda"
        with torch.set_grad_enabled(training), torch.cuda.amp.autocast(enabled=amp_enabled):
            _, loss = model(tokens, scaffold, targets)
        if training:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        total_loss += float(loss.detach().cpu())
        batches += 1
    return total_loss / max(batches, 1)


def main():
    args = parse_args()
    set_seed(args.seed)
    tokenizer = SmilesTokenizer.from_json(args.vocabulary)
    if len(tokenizer.vocabulary) != 117:
        raise ValueError("The released SAM-GPT vocabulary must contain 117 tokens")
    table = load_training_table(args.data, tokenizer)
    train_table = table[table.split.str.lower() == "train"].reset_index(drop=True)
    validation_table = table[table.split.str.lower() == "test"].reset_index(drop=True)
    if train_table.empty or validation_table.empty:
        raise ValueError("Expected non-empty 'train' and 'test' predefined splits")
    train_set = ScaffoldSmilesDataset(
        train_table, tokenizer, augmentation_probability=args.augmentation_probability
    )
    validation_set = ScaffoldSmilesDataset(validation_table, tokenizer)
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers
    )
    validation_loader = DataLoader(
        validation_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )
    device = choose_device(args.device)
    model = ScaffoldConditionedGPT(GPTConfig()).to(device)
    if args.initial_checkpoint:
        state = torch.load(args.initial_checkpoint, map_location=device)
        model.load_state_dict(state)
    optimizer = model.configure_optimizer(args.learning_rate, args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    args.output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_output.parent.mkdir(parents=True, exist_ok=True)
    history, best_loss = [], math.inf
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, device, optimizer, scaler)
        validation_loss = run_epoch(model, validation_loader, device)
        history.extend(
            [
                {"model_id": args.model_id, "dataset_id": args.dataset_id, "initialization": args.initialization, "split": "train", "step": epoch, "loss": train_loss},
                {"model_id": args.model_id, "dataset_id": args.dataset_id, "initialization": args.initialization, "split": "validation", "step": epoch, "loss": validation_loss},
            ]
        )
        print(f"epoch={epoch} train_loss={train_loss:.6f} validation_loss={validation_loss:.6f}")
        if validation_loss < best_loss:
            best_loss = validation_loss
            torch.save(model.state_dict(), args.output_checkpoint)
    with args.metrics_output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["model_id", "dataset_id", "initialization", "split", "step", "loss"],
        )
        writer.writeheader()
        writer.writerows(history)


if __name__ == "__main__":
    main()
