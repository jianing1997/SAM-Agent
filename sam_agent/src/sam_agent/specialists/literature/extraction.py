"""Project-native local-PDF knowledge extraction pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .clients import ChatJsonClient, DecimerRecognizer, MarkdownProvider
from .source_index import extract_doi


class PdfKnowledgeExtractor:
    def __init__(
        self,
        template_dir: Path,
        markdown_provider: MarkdownProvider,
        chat_client: ChatJsonClient,
        diagram_recognizer: DecimerRecognizer,
    ):
        self.template_dir = template_dir
        self.markdown_provider = markdown_provider
        self.chat_client = chat_client
        self.diagram_recognizer = diagram_recognizer

    def _template(self, system_type: str) -> dict[str, Any]:
        name = (
            "mixed_system_knowledge_card_template.json"
            if system_type == "mixed"
            else "single_system_knowledge_card_template.json"
        )
        path = self.template_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Literature template is missing: {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    def extract(self, pdf_path: Path) -> dict[str, Any]:
        markdown = self.markdown_provider.read(pdf_path)
        excerpt = markdown[:50000]
        metadata = self.chat_client.complete(
            "Extract bibliographic metadata from this paper excerpt. Return only a JSON "
            "object with paper_title, journal and year. Use 'N/A' when absent.\n\n"
            + excerpt[:20000]
        )
        systems_payload = self.chat_client.complete(
            "Identify every self-assembled monolayer (SAM) system in the paper. Return "
            "only JSON as {\"systems\": [{\"system_index\": 1, \"system_name\": "
            "\"...\", \"system_type\": \"single|mixed\", \"role\": "
            "\"target|control\"}]}. Do not invent systems.\n\n"
            + excerpt
        )
        systems = systems_payload.get("systems") or []
        if not isinstance(systems, list):
            raise ValueError("System-identification response has invalid systems")

        doi = extract_doi(markdown) or "N/A"
        diagrams = self.diagram_recognizer.recognize(pdf_path)
        cards = []
        for index, system in enumerate(systems, 1):
            if not isinstance(system, dict):
                continue
            template = self._template(str(system.get("system_type", "single")))
            prompt = (
                "Extract one SAM knowledge card for the specified system from the paper. "
                "Keep the supplied JSON schema exactly, use N/A for unsupported values, "
                "and return only one JSON object.\n\nSYSTEM:\n"
                + json.dumps(system, ensure_ascii=False)
                + "\n\nBIBLIOGRAPHY:\n"
                + json.dumps(metadata, ensure_ascii=False)
                + "\n\nDECIMER CANDIDATES:\n"
                + json.dumps(diagrams, ensure_ascii=False)
                + "\n\nSCHEMA:\n"
                + json.dumps(template, ensure_ascii=False)
                + "\n\nPAPER:\n"
                + excerpt
            )
            card = self.chat_client.complete(prompt)
            card_metadata = card.setdefault("metadata", {})
            if not isinstance(card_metadata, dict):
                raise ValueError("Knowledge-card response has invalid metadata")
            card_metadata.update(
                {
                    "document_id": pdf_path.stem,
                    "DOI": doi,
                    "paper_title": metadata.get("paper_title", "N/A"),
                    "journal": metadata.get("journal", "N/A"),
                    "year": metadata.get("year", "N/A"),
                    "system_id": f"{doi}_system{system.get('system_index', index)}",
                    "system_role": system.get("role", "target"),
                    "system_index": system.get("system_index", index),
                    "total_systems": len(systems),
                    "system_name": system.get("system_name", "N/A"),
                }
            )
            cards.append(card)

        return {
            "doi": doi,
            "document_id": pdf_path.stem,
            "system_count": len(cards),
            "knowledge_cards": cards,
            "source_path": str(pdf_path),
            "decimer_candidate_count": len(diagrams),
        }
