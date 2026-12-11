"""Project-owned paths for the device-efficiency classifier."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from ...paths import project_root

@dataclass(frozen=True)
class DeviceSettings:
    model_path: Path
    scaler_path: Path

    @classmethod
    def from_env(cls, root: str | Path | None = None) -> "DeviceSettings":
        resolved_root = Path(root).resolve() if root else project_root()
        zenodo_dir = os.getenv("SAM_DEVICE_ZENODO_DIR")
        assets = (
            Path(zenodo_dir).expanduser().resolve() / "model_weights"
            if zenodo_dir
            else resolved_root / "assets" / "device"
        )
        return cls(
            model_path=Path(
                os.getenv("SAM_DEVICE_MODEL_PATH", str(assets / "trained_models.pkl"))
            ).expanduser().resolve(),
            scaler_path=Path(
                os.getenv("SAM_DEVICE_SCALER_PATH", str(assets / "scaler_dict.pkl"))
            ).expanduser().resolve(),
        )
