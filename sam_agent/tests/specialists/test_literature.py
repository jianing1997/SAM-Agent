import json
import os
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sam_agent.specialists.literature import LiteratureAgent, LiteratureSettings
from sam_agent.specialists.literature.extraction import PdfKnowledgeExtractor
from sam_agent.specialists.literature.retrieval import LocalKnowledgeRetriever
from sam_agent.specialists.literature.source_index import resolve_pdf_path


class _Embedding:
    def embed_query(self, text):
        return [1.0, 0.0]


class _Extractor:
    def extract(self, path):
        return {
            "doi": "10.1/test",
            "document_id": path.stem,
            "system_count": 1,
            "knowledge_cards": [{"system_name": "SAM-A"}],
            "source_path": str(path),
            "decimer_candidate_count": 0,
        }


class _Markdown:
    def read(self, path):
        return "Paper DOI 10.1234/test. " + ("SAM evidence. " * 20)


class _Chat:
    def __init__(self):
        self.responses = iter(
            [
                {"paper_title": "Test paper", "journal": "Test Journal", "year": "2026"},
                {
                    "systems": [
                        {
                            "system_index": 1,
                            "system_name": "SAM-A",
                            "system_type": "single",
                            "role": "target",
                        }
                    ]
                },
                {"metadata": {}, "device_performance": {"pce": "25%"}},
            ]
        )

    def complete(self, prompt):
        return next(self.responses)


class _Decimer:
    def recognize(self, path):
        return []


class LiteratureTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.assets = self.root / "assets" / "literature"
        self.vector_dir = self.assets / "vector_store"
        self.vector_dir.mkdir(parents=True)
        self.settings = LiteratureSettings(
            runtime_dir=self.root / "runtime" / "literature",
            vector_dir=self.vector_dir,
            template_dir=self.assets / "templates",
            source_dirs=(self.assets / "sources",),
            mineru_url="http://127.0.0.1:8000/file_parse",
            chat_model="test",
            chat_base_url="https://example.invalid/v1",
        )

    def tearDown(self):
        self.temporary.cleanup()

    def test_doi_resolution_uses_project_sources(self):
        source_dir = self.assets / "sources"
        source_dir.mkdir(parents=True)
        pdf = source_dir / "paper.pdf"
        pdf.write_bytes(b"%PDF-1.4\n")
        pdf.with_suffix(".md").write_text("DOI: 10.1234/example", encoding="utf-8")
        self.assertEqual(
            resolve_pdf_path("https://doi.org/10.1234/example", (source_dir,)),
            pdf.resolve(),
        )

    def test_native_vector_retrieval_returns_structured_evidence(self):
        documents = [
            "System ID: sam-a\nDOI: 10.1/a\nSystem name: SAM-A\nSMILES: N/A\n"
            "device_performance.best_performance.pce: 25.0%\n"
            "processing_conditions.solvent: isopropanol\n"
            "practicality.stability_and_reliability.description: 90% after 1000 h",
            "System ID: sam-b\nDOI: 10.1/b\nSystem name: SAM-B\nSMILES: N/A",
        ]
        (self.vector_dir / "document.json").write_text(
            json.dumps(documents), encoding="utf-8"
        )
        (self.vector_dir / "vectors.json").write_text(
            json.dumps([[1.0, 0.0], [0.0, 1.0]]), encoding="utf-8"
        )
        retriever = LocalKnowledgeRetriever(self.vector_dir, _Embedding())
        payload = retriever.retrieve("best SAM", 1)
        self.assertEqual(payload["status"], "complete")
        self.assertEqual(payload["records"][0]["source"]["doi"], "10.1/a")
        claims = payload["records"][0]["claims"]
        self.assertEqual(
            claims["processing_conditions"]["processing_conditions.solvent"],
            "isopropanol",
        )
        self.assertIn(
            "practicality.stability_and_reliability.description",
            claims["stability"],
        )
        self.assertEqual(payload["top_k"], 1)

    def test_retrieval_caps_top_k_at_ten(self):
        documents = [
            f"System ID: sam-{index}\nDOI: 10.1/{index}\nSystem name: SAM-{index}"
            for index in range(12)
        ]
        (self.vector_dir / "document.json").write_text(
            json.dumps(documents), encoding="utf-8"
        )
        (self.vector_dir / "vectors.json").write_text(
            json.dumps([[1.0, float(index)] for index in range(12)]),
            encoding="utf-8",
        )
        retriever = LocalKnowledgeRetriever(self.vector_dir, _Embedding())
        payload = retriever.retrieve("best SAM", 50)
        self.assertEqual(payload["top_k"], 10)
        self.assertEqual(payload["completed_count"], 10)
        self.assertEqual(len(payload["records"]), 10)

    def test_request_schema_rejects_top_k_above_ten(self):
        from pydantic import ValidationError
        from sam_agent.contracts import LiteratureRequest

        with self.assertRaises(ValidationError):
            LiteratureRequest(
                operation="retrieve_local_knowledge",
                query="test",
                top_k=11,
            )

    def test_doi_query_uses_exact_local_records_without_embedding(self):
        documents = [
            "System ID: sam-a\nDOI: 10.1/a\nSystem name: SAM-A\nSMILES: N/A",
            "System ID: sam-b\nDOI: 10.1/b\nSystem name: SAM-B\nSMILES: N/A",
        ]
        (self.vector_dir / "document.json").write_text(
            json.dumps(documents), encoding="utf-8"
        )
        (self.vector_dir / "vectors.json").write_text(
            json.dumps([[1.0, 0.0], [0.0, 1.0]]), encoding="utf-8"
        )
        retriever = LocalKnowledgeRetriever(self.vector_dir, None)
        payload = retriever.retrieve("整理 DOI 10.1/b 的记录", 5)
        self.assertEqual(payload["retrieval_mode"], "exact_doi")
        self.assertEqual(payload["records"][0]["source"]["doi"], "10.1/b")

    def test_agent_returns_tool_result(self):
        pdf = self.root / "paper.pdf"
        pdf.write_bytes(b"%PDF-1.4\n")
        agent = LiteratureAgent(
            self.settings,
            extractor=_Extractor(),
            resolver=lambda source, roots: pdf,
        )
        result = agent.extract_local_pdf(str(pdf))
        self.assertEqual(result.status, "complete")
        self.assertEqual(result.records, [{"system_name": "SAM-A"}])

    def test_pdf_extraction_builds_one_knowledge_card(self):
        template_dir = self.assets / "templates"
        template_dir.mkdir(parents=True)
        template = {"metadata": {}, "device_performance": {}}
        for name in (
            "single_system_knowledge_card_template.json",
            "mixed_system_knowledge_card_template.json",
        ):
            (template_dir / name).write_text(json.dumps(template), encoding="utf-8")
        pdf = self.root / "paper.pdf"
        pdf.write_bytes(b"%PDF-1.4\n")
        extractor = PdfKnowledgeExtractor(
            template_dir, _Markdown(), _Chat(), _Decimer()
        )

        result = extractor.extract(pdf)

        self.assertEqual(result["system_count"], 1)
        metadata = result["knowledge_cards"][0]["metadata"]
        self.assertEqual(metadata["DOI"], "10.1234/test")
        self.assertEqual(metadata["paper_title"], "Test paper")
        self.assertEqual(metadata["system_name"], "SAM-A")

    def test_specialist_dispatches_explicit_operations(self):
        pdf = self.root / "paper.pdf"
        pdf.write_bytes(b"%PDF-1.4\n")
        agent = LiteratureAgent(
            self.settings,
            extractor=_Extractor(),
            resolver=lambda source, roots: pdf,
        )
        result = agent("extract_local_pdf", path=str(pdf))
        self.assertEqual(result.status, "complete")

    def test_missing_embedding_key_is_explicitly_unavailable(self):
        (self.vector_dir / "document.json").write_text(
            json.dumps(["System ID: one"]), encoding="utf-8"
        )
        (self.vector_dir / "vectors.json").write_text(
            json.dumps([[1.0, 0.0]]), encoding="utf-8"
        )
        agent = LiteratureAgent(self.settings)
        result = agent.retrieve_local_knowledge("query", 1)
        self.assertEqual(result.status, "unavailable")
        self.assertEqual(result.metadata["stage"], "embedding")

    def test_settings_use_public_rag_api_for_embeddings(self):
        previous = {key: os.environ.get(key) for key in (
            "SAM_RAG_EMBEDDING_API_KEY",
            "SAM_RAG_EMBEDDING_BASE_URL",
            "SAM_API_KEY",
            "SAM_API_BASE_URL",
            "OPENAI_API_KEY",
            "OPENAI_BASE_URL",
        )}
        try:
            for key in previous:
                os.environ.pop(key, None)
            os.environ["SAM_RAG_EMBEDDING_API_KEY"] = "shared-key"
            os.environ["SAM_RAG_EMBEDDING_BASE_URL"] = "https://example.invalid/v1/"
            settings = LiteratureSettings.from_env(self.root)
            self.assertEqual(settings.embedding_api_key, "shared-key")
            self.assertEqual(
                settings.embedding_base_url, "https://example.invalid/v1"
            )
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


if __name__ == "__main__":
    unittest.main()
