"""Literature specialist: local-PDF extraction and local knowledge retrieval."""

from __future__ import annotations

from pathlib import Path

from ...contracts import ToolResult
from .clients import (
    ChatJsonClient,
    DecimerRecognizer,
    MarkdownProvider,
    OpenAIEmbeddingClient,
)
from .extraction import PdfKnowledgeExtractor
from .retrieval import LocalKnowledgeRetriever
from .settings import LiteratureSettings
from .source_index import resolve_pdf_path


class LiteratureAgent:
    def __init__(
        self,
        settings: LiteratureSettings | None = None,
        *,
        extractor=None,
        retriever=None,
        resolver=resolve_pdf_path,
    ):
        self.settings = settings or LiteratureSettings.from_env()
        self._resolver = resolver
        self._extractor = extractor
        self._retriever = retriever

    def __call__(self, operation: str, path=None, query=None, top_k: int = 5):
        if operation == "extract_local_pdf":
            return self.extract_local_pdf(path)
        if operation == "retrieve_local_knowledge":
            return self.retrieve_local_knowledge(query, top_k)
        raise ValueError(f"unsupported literature operation: {operation}")

    def _get_extractor(self):
        if self._extractor is None:
            markdown = MarkdownProvider(self.settings.runtime_dir, self.settings.mineru_url)
            chat = ChatJsonClient(
                self.settings.chat_api_key,
                self.settings.chat_base_url,
                self.settings.chat_model,
            )
            decimer = DecimerRecognizer(
                self.settings.enable_decimer,
                self.settings.runtime_dir / "decimer",
            )
            self._extractor = PdfKnowledgeExtractor(
                self.settings.template_dir, markdown, chat, decimer
            )
        return self._extractor

    def _get_retriever(self):
        if self._retriever is None:
            embedding = OpenAIEmbeddingClient(
                self.settings.embedding_api_key,
                self.settings.embedding_base_url,
                self.settings.embedding_model,
            )
            self._retriever = LocalKnowledgeRetriever(
                self.settings.vector_dir, embedding
            )
        return self._retriever

    @staticmethod
    def _failure(capability: str, status: str, message: str, stage: str) -> ToolResult:
        return ToolResult(
            entity="literature_agent",
            capability=capability,
            status=status,
            evidence_type="retrieved_claim",
            message=message,
            metadata={"stage": stage},
        )

    def extract_local_pdf(self, path: str) -> ToolResult:
        capability = "extract_local_pdf"
        try:
            resolved = self._resolver(path, self.settings.source_dirs)
        except (FileNotFoundError, OSError) as exc:
            return self._failure(capability, "unavailable", str(exc), "source_resolution")
        except (TypeError, ValueError) as exc:
            return self._failure(capability, "error", str(exc), "source_resolution")
        try:
            payload = self._get_extractor().extract(Path(resolved))
        except (FileNotFoundError, RuntimeError, OSError) as exc:
            return self._failure(capability, "unavailable", str(exc), "extraction")
        except Exception as exc:
            return self._failure(capability, "error", str(exc), "extraction")
        records = payload.get("knowledge_cards") or []
        return ToolResult(
            entity="literature_agent",
            capability=capability,
            status="complete" if records else "partial",
            evidence_type="retrieved_claim",
            records=records,
            message=None if records else "No SAM knowledge cards were extracted.",
            metadata={
                "doi": payload.get("doi"),
                "document_id": payload.get("document_id"),
                "system_count": payload.get("system_count", len(records)),
                "source_path": payload.get("source_path", str(resolved)),
                "decimer_candidate_count": payload.get("decimer_candidate_count", 0),
            },
        )

    def retrieve_local_knowledge(self, query: str, top_k: int) -> ToolResult:
        capability = "retrieve_local_knowledge"
        try:
            payload = self._get_retriever().retrieve(query, top_k)
        except FileNotFoundError as exc:
            return self._failure(capability, "unavailable", str(exc), "vector_store")
        except RuntimeError as exc:
            return self._failure(capability, "unavailable", str(exc), "embedding")
        except Exception as exc:
            return self._failure(capability, "error", str(exc), "retrieval")
        return ToolResult(
            entity="literature_agent",
            capability=capability,
            status=payload.get("status", "error"),
            evidence_type="retrieved_claim",
            records=payload.get("records") or [],
            invalid_records=payload.get("invalid_records") or [],
            message=payload.get("message"),
            metadata={
                "top_k": payload.get("top_k"),
                "completed_count": payload.get("completed_count"),
                "retrieval_mode": payload.get("retrieval_mode"),
            },
        )
