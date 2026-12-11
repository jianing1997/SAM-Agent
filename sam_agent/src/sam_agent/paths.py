"""Shared filesystem locations for the public SAM-Agent runtime."""

from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    configured = os.getenv("SAM_AGENT_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


def runtime_root(root: str | Path | None = None) -> Path:
    configured = os.getenv("SAM_AGENT_RUNTIME_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    return (Path(root).resolve() if root else project_root()) / "runtime"
