"""Paths and execution settings for the project-owned SAM-GPT model."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from ...paths import project_root

@dataclass(frozen=True)
class GenerationSettings:
    model_path: Path
    vocabulary_path: Path
    device: str

    @classmethod
    def from_env(cls, root: str | Path | None = None) -> "GenerationSettings":
        resolved_root = Path(root).resolve() if root else project_root()
        zenodo_dir = os.getenv("SAM_GENERATION_ZENODO_DIR")
        if zenodo_dir:
            package = Path(zenodo_dir).expanduser().resolve()
            default_model = package / "weights" / "sam_extended_data_transfer_learning_2.pt"
            default_vocabulary = (
                package / "training_data" / "tokenizer" / "117_tokens_stoi.json"
            )
        else:
            assets = resolved_root / "assets" / "generation"
            default_model = assets / "sam_gpt.pt"
            default_vocabulary = assets / "vocabulary.json"
        return cls(
            model_path=Path(
                os.getenv("SAM_GENERATOR_MODEL_PATH", str(default_model))
            ).expanduser().resolve(),
            vocabulary_path=Path(
                os.getenv("SAM_GENERATOR_VOCABULARY_PATH", str(default_vocabulary))
            ).expanduser().resolve(),
            device=os.getenv("SAM_GENERATOR_DEVICE", "auto"),
        )
