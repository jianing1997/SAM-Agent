"""Structured retrieval from the project-owned local SAM vector store."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

import numpy as np


class EmbeddingClient(Protocol):
    def embed_query(self, text: str) -> list[float]: ...


class LocalKnowledgeRetriever:
    def __init__(self, vector_dir: Path, embedding_client: EmbeddingClient):
        self.vector_dir = vector_dir
        self.embedding_client = embedding_client
        self._signature = None
        self._documents: list[str] = []
        self._vectors: np.ndarray | None = None

    def _load(self) -> None:
        document_file = self.vector_dir / "document.json"
        vector_file = self.vector_dir / "vectors.json"
        if not document_file.is_file() or not vector_file.is_file():
            raise FileNotFoundError(
                f"Project vector store is incomplete under {self.vector_dir}"
            )
        signature = (
            vector_file.stat().st_size,
            vector_file.stat().st_mtime_ns,
            document_file.stat().st_size,
            document_file.stat().st_mtime_ns,
        )
        if signature == self._signature:
            return

        documents = json.loads(document_file.read_text(encoding="utf-8"))
        vectors = np.asarray(
            json.loads(vector_file.read_text(encoding="utf-8")), dtype=float
        )
        if not isinstance(documents, list) or vectors.ndim != 2:
            raise ValueError("Project vector store has invalid data")
        if len(documents) != len(vectors):
            raise ValueError(
                "Project vector documents and vectors have different lengths"
            )
        self._documents = [str(item) for item in documents]
        self._vectors = vectors
        self._signature = signature

    @staticmethod
    def _fields(document: str) -> dict[str, str]:
        fields = {}
        for raw_line in document.splitlines():
            line = raw_line.strip()
            if line and not line.startswith("[") and ":" in line:
                key, value = line.split(":", 1)
                fields[key.strip()] = value.strip()
        return fields

    @staticmethod
    def _pick(
        fields: dict[str, str], prefixes: tuple[str, ...], limit: int
    ) -> dict[str, str]:
        selected = {}
        for key, value in fields.items():
            if any(key.startswith(prefix) for prefix in prefixes):
                selected[key] = value[:700]
                if len(selected) >= limit:
                    break
        return selected

    @staticmethod
    def _query_doi(query: str) -> str | None:
        marker = "10."
        start = query.find(marker)
        if start < 0:
            return None
        candidate = query[start:].split()[0].strip(".,;:()[]{}<>'\"")
        return candidate if "/" in candidate else None

    def _record(self, document: str, score: float, index: int) -> dict[str, Any]:
        fields = self._fields(document)
        return {
            "evidence_id": f"RAG-{index + 1:04d}",
            "similarity": round(float(score), 6),
            "source": {
                "doi": fields.get("DOI"),
                "title": fields.get("Paper title"),
                "journal": fields.get("Journal"),
                "year": fields.get("Year"),
                "system_id": fields.get("System ID"),
            },
            "identity": {
                "system_name": fields.get("System name"),
                "system_role": fields.get("System role"),
                "reported_smiles": fields.get("SMILES"),
            },
            "claims": {
                "processing_conditions": self._pick(
                    fields, ("processing_conditions.",), 20
                ),
                "device_performance": self._pick(
                    fields,
                    (
                        "device_performance.best_performance.",
                        "device_performance.reference_performance.",
                    ),
                    20,
                ),
                "structure_features": self._pick(
                    fields, ("intrinsic_structure_features.",), 20
                ),
                "anchoring": self._pick(
                    fields, ("intrinsic_structure_features.anchor_group.",), 8
                ),
                "interface_effects": self._pick(
                    fields,
                    ("interface_effects.",),
                    20,
                ),
                "stability": self._pick(
                    fields, ("practicality.stability_and_reliability.",), 20
                ),
                "synthesis_or_supply": self._pick(
                    fields,
                    (
                        "practicality.synthetic_feasibility.",
                        "practicality.solubility_and_processability.",
                    ),
                    12,
                ),
                "design_insights": self._pick(
                    fields, ("design_insights.",), 20
                ),
            },
            "requires_source_verification": True,
        }

    def retrieve(self, query: str, top_k: int = 5) -> dict[str, Any]:
        self._load()
        top_k = max(1, min(int(top_k), 10))
        requested_doi = self._query_doi(query)
        exact_indices = []
        if requested_doi:
            exact_indices = [
                index
                for index, document in enumerate(self._documents)
                if self._fields(document).get("DOI", "").lower()
                == requested_doi.lower()
            ]
        if exact_indices:
            limit = min(top_k, len(exact_indices))
            records = [
                self._record(self._documents[index], 1.0, rank)
                for rank, index in enumerate(exact_indices[:limit])
            ]
            return {
                "status": "complete",
                "records": records,
                "top_k": top_k,
                "completed_count": len(records),
                "retrieval_mode": "exact_doi",
            }
        query_vector = np.asarray(self.embedding_client.embed_query(query), dtype=float)
        if self._vectors is None or query_vector.ndim != 1:
            raise ValueError("Embedding service returned an invalid query vector")
        if self._vectors.shape[1] != query_vector.shape[0]:
            raise ValueError("Query embedding dimension does not match the vector store")

        denominator = np.linalg.norm(self._vectors, axis=1) * np.linalg.norm(query_vector)
        scores = np.divide(
            self._vectors @ query_vector,
            denominator,
            out=np.zeros(len(self._vectors), dtype=float),
            where=denominator != 0,
        )
        limit = min(top_k, len(scores))
        indices = scores.argsort()[-limit:][::-1] if limit else []
        records = [
            self._record(self._documents[index], scores[index], rank)
            for rank, index in enumerate(indices)
        ]
        return {
            "status": "complete" if records else "partial",
            "records": records,
            "top_k": top_k,
            "completed_count": len(records),
            "retrieval_mode": "semantic",
        }
