"""Network and artifact settings for cheminformatics operations."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from ...paths import project_root, runtime_root

@dataclass(frozen=True)
class CheminformaticsSettings:
    runtime_dir: Path
    http_timeout: float = 20.0
    molport_api_key: str | None = field(default=None, repr=False)

    @classmethod
    def from_env(
        cls, root: str | Path | None = None
    ) -> "CheminformaticsSettings":
        resolved_root = Path(root).resolve() if root else project_root()
        return cls(
            runtime_dir=runtime_root(resolved_root) / "cheminformatics",
            http_timeout=float(os.getenv("SAM_CHEMINFORMATICS_HTTP_TIMEOUT", "20")),
            molport_api_key=os.getenv("MOLPORT_API_KEY"),
        )
