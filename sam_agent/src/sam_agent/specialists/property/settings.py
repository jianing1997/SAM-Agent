"""Project-owned paths and execution settings for UniMol property models."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from ...paths import project_root

@dataclass(frozen=True)
class PropertySettings:
    asset_dir: Path
    backbone_dir: Path | None = None
    fine_tuned_dir: Path | None = None
    device: str = "auto"
    batch_size: int = 32

    @classmethod
    def from_env(cls, root: str | Path | None = None) -> "PropertySettings":
        resolved_root = Path(root).resolve() if root else project_root()
        zenodo_dir = os.getenv("SAM_PROPERTY_ZENODO_DIR")
        if zenodo_dir:
            asset_dir = Path(zenodo_dir).expanduser().resolve()
            backbone_dir = asset_dir / "model_weights" / "unimol_backbone"
            fine_tuned_dir = asset_dir / "model_weights" / "fine_tuned"
        else:
            asset_dir = Path(
                os.getenv(
                    "SAM_PROPERTY_ASSET_DIR",
                    str(resolved_root / "assets" / "property"),
                )
            ).expanduser().resolve()
            backbone_dir = None
            fine_tuned_dir = None
        return cls(
            asset_dir=asset_dir,
            backbone_dir=backbone_dir,
            fine_tuned_dir=fine_tuned_dir,
            device=os.getenv("SAM_PROPERTY_DEVICE", "auto"),
            batch_size=int(os.getenv("SAM_PROPERTY_BATCH_SIZE", "32")),
        )

    def model_dir(self, property_name: str) -> Path:
        if self.fine_tuned_dir is not None:
            base = self.fine_tuned_dir
            name = (
                "dipole_moment"
                if property_name.upper() == "DM"
                else property_name.lower()
            )
        else:
            base = self.asset_dir
            name = "dm" if property_name.upper() == "DM" else property_name.lower()
        return base / name

    def pretrained_dir(self) -> Path:
        return self.backbone_dir or self.asset_dir
