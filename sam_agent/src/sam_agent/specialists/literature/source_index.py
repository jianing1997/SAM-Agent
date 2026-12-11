"""Resolve local PDFs or DOIs using project-configured source directories."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable


DOI_PATTERN = re.compile(r"10\.\d{4,9}/[-._;()/:A-Z0-9]+", re.IGNORECASE)


def extract_doi(text: str) -> str | None:
    match = DOI_PATTERN.search(text or "")
    return match.group(0).rstrip(").,;]") if match else None


def resolve_pdf_path(source: str, source_dirs: Iterable[Path]) -> Path:
    path = Path(source).expanduser()
    if path.suffix.lower() == ".pdf":
        if path.is_file():
            return path.resolve()
        raise FileNotFoundError(f"PDF not found: {source}")

    doi = extract_doi(source)
    if not doi:
        raise ValueError("Expected an existing PDF path or a DOI.")

    matches: list[Path] = []
    for root in source_dirs:
        if not root.is_dir():
            continue
        for markdown in root.rglob("*.md"):
            sibling_pdf = markdown.with_suffix(".pdf")
            if not sibling_pdf.is_file():
                continue
            document_dois = {
                match.rstrip(").,;]").lower()
                for match in DOI_PATTERN.findall(
                    markdown.read_text(encoding="utf-8", errors="replace")
                )
            }
            if doi.lower() in document_dois:
                matches.append(sibling_pdf.resolve())
    if not matches:
        raise FileNotFoundError(f"No local PDF/Markdown pair matches DOI {doi}.")
    return sorted(set(matches))[0]
