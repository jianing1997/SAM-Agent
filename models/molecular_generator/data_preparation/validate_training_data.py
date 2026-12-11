"""Validate released generator training tables against the public vocabulary."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

from sam_gpt import SmilesTokenizer, load_training_table  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--vocabulary", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    tokenizer = SmilesTokenizer.from_json(args.vocabulary)
    table = load_training_table(args.data, tokenizer)
    summary = {
        "file": str(args.data),
        "valid_records": len(table),
        "split_counts": table.split.value_counts(dropna=False).to_dict(),
        "duplicate_smiles": int(table.smiles.duplicated().sum()),
        "vocabulary_size": len(tokenizer.vocabulary),
    }
    payload = json.dumps(summary, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
