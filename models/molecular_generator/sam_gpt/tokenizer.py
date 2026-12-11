"""Tokenizer used by the released 117-token SAM-GPT models."""

from __future__ import annotations

import json
import re
from pathlib import Path

TOKEN_PATTERN = re.compile(
    r"(\[[^\]]+]|<|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|>|\*|\$|%[0-9]{2}|[0-9])"
)


class SmilesTokenizer:
    """Tokenize, pad, encode, and decode SMILES strings."""

    def __init__(self, vocabulary: dict[str, int]):
        self.vocabulary = vocabulary
        self.inverse_vocabulary = {index: token for token, index in vocabulary.items()}
        if len(self.inverse_vocabulary) != len(vocabulary):
            raise ValueError("Vocabulary indices must be unique")
        if "<" not in vocabulary:
            raise ValueError("Vocabulary must contain the '<' padding token")

    @classmethod
    def from_json(cls, path: str | Path) -> "SmilesTokenizer":
        vocabulary = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls({str(token): int(index) for token, index in vocabulary.items()})

    def tokenize(self, smiles: str) -> list[str]:
        tokens = TOKEN_PATTERN.findall(str(smiles).strip())
        if not tokens or "".join(tokens) != str(smiles).strip():
            raise ValueError(f"Unsupported SMILES tokens: {smiles}")
        missing = sorted({token for token in tokens if token not in self.vocabulary})
        if missing:
            raise ValueError(f"Tokens absent from the vocabulary: {missing}")
        return tokens

    def encode(self, smiles: str, max_length: int, pad: bool = True) -> list[int]:
        tokens = self.tokenize(smiles)
        if len(tokens) > max_length:
            raise ValueError(f"SMILES has {len(tokens)} tokens; maximum is {max_length}")
        if pad:
            tokens += ["<"] * (max_length - len(tokens))
        return [self.vocabulary[token] for token in tokens]

    def decode(self, indices) -> str:
        return "".join(self.inverse_vocabulary[int(index)] for index in indices).replace(
            "<", ""
        )
