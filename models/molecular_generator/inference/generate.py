"""Generate scaffold-conditioned molecules from a released SAM-GPT checkpoint."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

from sam_gpt import GPTConfig, ScaffoldConditionedGPT, SmilesTokenizer  # noqa: E402
from sam_gpt.model import sample_tokens  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--vocabulary", type=Path, required=True)
    parser.add_argument("--scaffolds", type=Path, required=True, help="CSV with scaffold_id and scaffold_smiles")
    parser.add_argument("--anchor-smiles", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--attempts", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    tokenizer = SmilesTokenizer.from_json(args.vocabulary)
    model = ScaffoldConditionedGPT(GPTConfig()).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()
    scaffolds = pd.read_csv(args.scaffolds)
    required = {"scaffold_id", "scaffold_smiles"}
    if not required.issubset(scaffolds.columns):
        raise ValueError(f"Scaffold table requires columns: {sorted(required)}")
    prefix_ids = tokenizer.encode(args.anchor_smiles, 99, pad=False)
    rows = []
    for record in scaffolds.itertuples(index=False):
        scaffold_ids = tokenizer.encode(str(record.scaffold_smiles), 100)
        for start in range(0, args.attempts, args.batch_size):
            size = min(args.batch_size, args.attempts - start)
            prefix = torch.tensor(prefix_ids, dtype=torch.long, device=device)[None, :].repeat(size, 1)
            scaffold = torch.tensor(scaffold_ids, dtype=torch.long, device=device)[None, :].repeat(size, 1)
            sampled = sample_tokens(
                model, prefix, scaffold, args.max_new_tokens, args.temperature, args.top_k
            )
            for offset, token_row in enumerate(sampled):
                raw = tokenizer.decode(token_row)
                molecule = Chem.MolFromSmiles(raw)
                canonical = Chem.MolToSmiles(molecule, canonical=True) if molecule else None
                murcko = None
                if molecule:
                    scaffold_molecule = MurckoScaffold.GetScaffoldForMol(molecule)
                    if scaffold_molecule.GetNumAtoms():
                        murcko = Chem.MolToSmiles(scaffold_molecule, canonical=True)
                rows.append(
                    {
                        "scaffold_id": record.scaffold_id,
                        "scaffold_smiles": record.scaffold_smiles,
                        "anchor_prompt_smiles": args.anchor_smiles,
                        "seed": args.seed,
                        "attempt_index": start + offset,
                        "raw_smiles": raw,
                        "valid": molecule is not None,
                        "canonical_smiles": canonical,
                        "murcko_smiles": murcko,
                    }
                )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
