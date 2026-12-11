"""Paths and execution settings for externally supplied RetroStar assets."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

from ...paths import project_root

@dataclass(frozen=True)
class SynthesisSettings:
    starting_molecules: Path
    template_rules: Path
    one_step_checkpoint: Path
    value_checkpoint: Path
    iterations: int = 60
    expansion_topk: int = 50
    device: str = "auto"

    @classmethod
    def from_env(cls, root: str | Path | None = None) -> "SynthesisSettings":
        resolved_root = Path(root).resolve() if root else project_root()
        external_assets = os.getenv("SAM_SYNTHESIS_ASSET_DIR")
        if external_assets:
            assets = Path(external_assets).expanduser().resolve()
            starting_molecules = assets / "dataset" / "origin_dict.csv"
            template_rules = assets / "one_step_model" / "template_rules_1.dat"
            one_step_checkpoint = (
                assets / "one_step_model" / "saved_rollout_state_1_2048.ckpt"
            )
            value_checkpoint = assets / "saved_models" / "best_epoch_final_4.pt"
        else:
            # Backward-compatible layout used by the manuscript execution tree.
            assets = resolved_root / "assets" / "synthesis"
            starting_molecules = assets / "origin_dict.csv"
            template_rules = assets / "template_rules_1.dat"
            one_step_checkpoint = assets / "saved_rollout_state_1_2048.ckpt"
            value_checkpoint = assets / "best_epoch_final_4.pt"
        return cls(
            starting_molecules=starting_molecules,
            template_rules=template_rules,
            one_step_checkpoint=one_step_checkpoint,
            value_checkpoint=value_checkpoint,
            iterations=int(os.getenv("SAM_RETROSTAR_ITERATIONS", "60")),
            expansion_topk=int(os.getenv("SAM_RETROSTAR_TOPK", "50")),
            device=os.getenv("SAM_RETROSTAR_DEVICE", "auto"),
        )

    def with_device(self, device: str) -> "SynthesisSettings":
        return replace(self, device=device)
