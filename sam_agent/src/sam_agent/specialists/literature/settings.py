"""Configuration owned by the standalone SAM-Agent project."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from ...paths import project_root, runtime_root

@dataclass(frozen=True)
class LiteratureSettings:
    runtime_dir: Path
    vector_dir: Path
    template_dir: Path
    source_dirs: tuple[Path, ...]
    mineru_url: str
    chat_model: str
    chat_base_url: str
    chat_api_key: str | None = field(default=None, repr=False)
    embedding_model: str = "text-embedding-3-large"
    embedding_base_url: str = "https://api.openai.com/v1"
    embedding_api_key: str | None = field(default=None, repr=False)
    enable_decimer: bool = False

    @classmethod
    def from_env(cls, root: str | Path | None = None) -> "LiteratureSettings":
        resolved_root = Path(root).resolve() if root else project_root()
        assets = resolved_root / "assets" / "literature"
        rag_package = os.getenv("SAM_RAG_ZENODO_DIR")
        vector_dir = (
            Path(rag_package).expanduser().resolve() / "vector_store"
            if rag_package
            else assets / "vector_store"
        )
        template_dir = Path(
            os.getenv("SAM_LITERATURE_TEMPLATE_DIR", str(resolved_root / "configs"))
        ).expanduser().resolve()
        configured_sources = os.getenv("SAM_LITERATURE_SOURCE_DIRS", "")
        source_dirs = tuple(
            Path(item).expanduser().resolve()
            for item in configured_sources.split(os.pathsep)
            if item
        ) or (assets / "sources",)

        deepseek_key = os.getenv("DEEPSEEK_API_KEY")
        openai_key = os.getenv("OPENAI_API_KEY")
        shared_api_key = (
            os.getenv("SAM_RAG_EMBEDDING_API_KEY")
            or os.getenv("SAM_API_KEY")
            or openai_key
        )
        shared_base_url = (
            os.getenv("SAM_RAG_EMBEDDING_BASE_URL")
            or os.getenv("SAM_API_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        )
        provider = os.getenv("SAM_LITERATURE_CHAT_PROVIDER", "deepseek")
        if provider == "openai":
            chat_key = openai_key
            chat_model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
            chat_base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        else:
            chat_key = deepseek_key
            chat_model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
            chat_base = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")

        return cls(
            runtime_dir=runtime_root(resolved_root) / "literature",
            vector_dir=vector_dir,
            template_dir=template_dir,
            source_dirs=source_dirs,
            mineru_url=os.getenv(
                "SAM_MINERU_URL", "http://127.0.0.1:8000/file_parse"
            ),
            chat_model=chat_model,
            chat_base_url=chat_base.rstrip("/"),
            chat_api_key=chat_key,
            embedding_model=os.getenv(
                "SAM_RAG_EMBEDDING_MODEL", "text-embedding-3-large"
            ),
            embedding_base_url=os.getenv(
                "SAM_RAG_EMBEDDING_BASE_URL", shared_base_url
            ).rstrip("/"),
            embedding_api_key=shared_api_key,
            enable_decimer=os.getenv("SAM_ENABLE_DECIMER", "0") == "1",
        )
