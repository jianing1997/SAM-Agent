"""Narrow external-service clients used only by the Literature backend."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def parse_json_object(text: str) -> dict[str, Any]:
    cleaned = (text or "").strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    start, end = cleaned.find("{"), cleaned.rfind("}") + 1
    if start < 0 or end <= start:
        raise ValueError("LLM response did not contain a JSON object")
    value = json.loads(cleaned[start:end])
    if not isinstance(value, dict):
        raise ValueError("LLM response JSON was not an object")
    return value


class ChatJsonClient:
    def __init__(self, api_key: str | None, base_url: str, model: str):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model

    def complete(self, prompt: str) -> dict[str, Any]:
        if not self.api_key:
            raise RuntimeError("Literature chat API key is not configured")
        import requests

        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
            },
            timeout=120,
        )
        response.raise_for_status()
        return parse_json_object(response.json()["choices"][0]["message"]["content"])


class MarkdownProvider:
    def __init__(self, runtime_dir: Path, mineru_url: str):
        self.cache_dir = runtime_dir / "markdown"
        self.mineru_output_dir = runtime_dir / "mineru"
        self.mineru_url = mineru_url

    def read(self, pdf_path: Path) -> str:
        adjacent = pdf_path.with_suffix(".md")
        cached = self.cache_dir / f"{pdf_path.stem}.md"
        for candidate in (adjacent, cached):
            if candidate.is_file():
                return candidate.read_text(encoding="utf-8", errors="replace")

        import requests

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.mineru_output_dir.mkdir(parents=True, exist_ok=True)
        with pdf_path.open("rb") as stream:
            response = requests.post(
                self.mineru_url,
                params={
                    "parse_method": "ocr",
                    "output_dir": str(self.mineru_output_dir),
                    "return_md": "true",
                    "return_images": "false",
                    "response_format_zip": "false",
                },
                files={"files": (pdf_path.name, stream, "application/pdf")},
                timeout=300,
            )
        response.raise_for_status()
        try:
            payload = response.json()
        except ValueError:
            markdown = response.text
        else:
            markdown = (
                payload.get("markdown")
                or payload.get("md")
                or payload.get("content")
                or payload.get("text")
            )
        if not markdown or len(markdown.strip()) <= 100:
            raise RuntimeError("MinerU did not return usable Markdown")
        cached.write_text(markdown, encoding="utf-8")
        return markdown


class OpenAIEmbeddingClient:
    def __init__(self, api_key: str | None, base_url: str, model: str):
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self._client = None

    def embed_query(self, text: str) -> list[float]:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is required for local knowledge retrieval")
        if self._client is None:
            from langchain_openai import OpenAIEmbeddings

            self._client = OpenAIEmbeddings(
                model=self.model,
                openai_api_base=self.base_url,
                openai_api_key=self.api_key,
                request_timeout=30,
                max_retries=0,
            )
        return self._client.embed_query(text.replace("\n", " "))


class DecimerRecognizer:
    """Optional DECIMER integration; dependencies are loaded only when enabled."""

    def __init__(self, enabled: bool, output_dir: Path):
        self.enabled = enabled
        self.output_dir = output_dir

    def recognize(self, pdf_path: Path) -> list[dict[str, str]]:
        if not self.enabled:
            return []
        try:
            from DECIMER import predict_SMILES
            from decimer_segmentation import segment_chemical_structures
        except ImportError as exc:
            raise RuntimeError(
                "DECIMER was enabled but DECIMER dependencies are unavailable"
            ) from exc
        self.output_dir.mkdir(parents=True, exist_ok=True)
        images = segment_chemical_structures(str(pdf_path))
        records = []
        for index, image in enumerate(images, 1):
            image_path = self.output_dir / f"{pdf_path.stem}-{index}.png"
            image.save(image_path)
            records.append(
                {"image_path": str(image_path), "smiles": predict_SMILES(str(image_path))}
            )
        return records
