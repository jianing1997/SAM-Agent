"""Resolve Uni-Mol backbone resources supplied by the Zenodo package."""

from __future__ import annotations

import os
from pathlib import Path

WEIGHT_DIR = os.environ.get(
    "UNIMOL_WEIGHT_DIR", str(Path(__file__).resolve().parent)
)


def weight_download(pretrain, save_path, local_dir_use_symlinks=True):
    """Require a local backbone file instead of downloading large assets."""
    del local_dir_use_symlinks
    expected = Path(save_path) / pretrain
    if expected.is_file():
        return
    raise FileNotFoundError(
        f"Required Uni-Mol asset not found: {expected}. "
        "Set UNIMOL_WEIGHT_DIR to the Zenodo model_weights/unimol_backbone directory."
    )
