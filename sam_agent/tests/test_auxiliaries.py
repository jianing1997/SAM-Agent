import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sam_agent.auxiliaries.python_executor import PythonExecutor
from sam_agent.auxiliaries.web_search import WebSearch, WebSearchSettings


class _Response:
    def raise_for_status(self):
        return None

    def json(self):
        return {
            "results": [
                {
                    "title": "SAM review",
                    "url": "https://example.org/sam",
                    "content": "Self-assembled monolayer review.",
                    "raw_content": "Primary page content.",
                    "score": 0.9,
                }
            ]
        }


class _Session:
    def post(self, url, json, timeout):
        self.request = {"url": url, "json": json, "timeout": timeout}
        return _Response()


class _LongResponse:
    def raise_for_status(self):
        return None

    def json(self):
        return {
            "results": [
                {
                    "title": "Long supplier page",
                    "url": "https://example.org/product",
                    "content": "s" * 1500,
                    "raw_content": (
                        "navigation " * 300
                        + "CAS 4672-30-4 Product No P2122 Purity 98% Package 1 g. "
                        + "details " * 100
                        + "unrelated toxic nerve agents discussion "
                        + "Call phone 123 or email sales@example.org for marketing. "
                        + "footer " * 300
                    ),
                    "score": 0.8,
                }
            ]
            + [
                {
                    "title": f"Additional supplier result {index}",
                    "url": f"https://example.org/product/{index}",
                    "content": "summary " * 300,
                    "raw_content": "CAS 4672-30-4 Purity 98% Package 1 g. " * 100,
                    "score": 0.7,
                }
                for index in range(10)
            ],
        }


class _LongSession:
    def post(self, url, json, timeout):
        return _LongResponse()


class AuxiliaryTests(unittest.TestCase):
    def test_web_search_requires_key(self):
        result = WebSearch(WebSearchSettings(api_key=None))("SAM solar cells")
        self.assertEqual(result.status, "unavailable")
        self.assertIn("TAVILY_API_KEY", result.message)

    def test_web_search_returns_source_records(self):
        session = _Session()
        settings = WebSearchSettings(api_key="test", timeout=1, max_results=3)
        result = WebSearch(settings, session=session)("SAM solar cells")
        self.assertEqual(result.status, "complete")
        self.assertEqual(result.records[0]["url"], "https://example.org/sam")
        self.assertEqual(result.records[0]["content"], "Self-assembled monolayer review.")
        self.assertEqual(
            set(result.records[0]),
            {"title", "url", "content", "score", "retrieved_at"},
        )
        self.assertIsNotNone(result.records[0]["retrieved_at"])
        self.assertEqual(session.request["json"]["max_results"], 3)
        self.assertFalse(session.request["json"]["include_raw_content"])

    def test_web_search_compacts_model_visible_page_text(self):
        settings = WebSearchSettings(api_key="test", timeout=1, max_results=1)
        result = WebSearch(settings, session=_LongSession())(
            "supplier page CAS 4672-30-4"
        )
        record = result.records[0]
        self.assertLessEqual(len(record["content"]), WebSearch.content_limit)
        self.assertEqual(
            set(record), {"title", "url", "content", "score", "retrieved_at"}
        )
        total_text = sum(
            len(item.get("content") or "")
            for item in result.records
        )
        self.assertLessEqual(total_text, WebSearch.total_text_limit)

    def test_web_search_stops_after_per_task_call_budget(self):
        settings = WebSearchSettings(
            api_key="test", timeout=1, max_results=1, max_calls=2
        )
        search = WebSearch(settings, session=_Session())
        self.assertEqual(search("SAM review").status, "complete")
        self.assertEqual(search("SAM review").status, "complete")
        exhausted = search("third overlapping search")
        self.assertEqual(exhausted.status, "unavailable")
        self.assertIn("web-search budget", exhausted.message)
        self.assertEqual(exhausted.metadata["call_count"], 2)

    def test_web_search_filters_results_for_a_different_compound(self):
        class _MixedResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "results": [
                        {
                            "title": "Target CAS 4672-30-4 product",
                            "url": "https://example.org/target",
                            "content": "CAS 4672-30-4 purity 98%",
                            "raw_content": "CAS 4672-30-4 package 1 g",
                        },
                        {
                            "title": "Different ester CAS 54553-21-8",
                            "url": "https://example.org/wrong",
                            "content": "diethyl phenethyl phosphonate",
                            "raw_content": "CAS 54553-21-8",
                        },
                    ]
                }

        class _MixedSession:
            def post(self, url, json, timeout):
                return _MixedResponse()

        search = WebSearch(
            WebSearchSettings(api_key="test", max_calls=1),
            session=_MixedSession(),
        )
        result = search('supplier "2-phenylethylphosphonic acid" CAS 4672-30-4')
        self.assertEqual([r["url"] for r in result.records], ["https://example.org/target"])

    def test_python_executor_returns_expression_and_stdout(self):
        executor = PythonExecutor()
        result = executor("print('ready')\n2 + 3")
        self.assertEqual(result.status, "complete")
        self.assertEqual(result.records[0]["stdout"], "ready\n")
        self.assertEqual(result.records[0]["result"], "5")

    def test_python_executor_retains_repl_state(self):
        executor = PythonExecutor()
        executor("x = 7")
        result = executor("x * 2")
        self.assertEqual(result.records[0]["result"], "14")

    def test_python_executor_reports_errors(self):
        result = PythonExecutor()("1 / 0")
        self.assertEqual(result.status, "error")
        self.assertIn("ZeroDivisionError", result.message)


if __name__ == "__main__":
    unittest.main()
