"""Step 5 unit tests: FastAPI endpoints and dashboard UI serving."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag_router.api import create_app
from rag_router.config import RetrievalConfig, load_settings
from rag_router.llm import FakeLLMClient
from rag_router.retrieval import HashingEmbedder, HybridRetriever, LexicalOverlapReranker
from rag_router.schemas import EvalCase
from rag_router.telemetry import TelemetryStore


class TestStep5API(unittest.TestCase):
    def _build_client(self, tmpdir: str) -> TestClient:
        settings = load_settings()
        settings.storage.index_dir = str(Path(tmpdir) / "index")
        retriever = HybridRetriever(
            retrieval_config=RetrievalConfig(bm25_top_k=4, dense_top_k=4, rerank_top_k=2),
            embedder=HashingEmbedder(dim=128),
            reranker=LexicalOverlapReranker(),
        )
        store = TelemetryStore(Path(tmpdir) / "telemetry.db")
        app = create_app(
            settings=settings,
            retriever=retriever,
            llm_client=FakeLLMClient(),
            telemetry=store,
            load_saved_index=False,
        )
        return TestClient(app)

    def test_dashboard_health_ingest_query_metrics_and_eval(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            client = self._build_client(tmpdir)

            # Dashboard HTML & health
            home = client.get("/")
            self.assertEqual(home.status_code, 200)
            self.assertIn("Self-Evaluating Hybrid RAG", home.text)

            health = client.get("/health").json()
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["indexed_chunks"], 0)

            prompts = client.get("/prompts").json()
            self.assertGreaterEqual(len(prompts), 4)

            # Query fails cleanly on empty index
            empty_q = client.post("/query", json={"query": "What is BM25?"})
            self.assertEqual(empty_q.status_code, 400)

            # Ingest documents
            ing = client.post(
                "/ingest",
                json={
                    "documents": [
                        {
                            "doc_id": "doc_bm25",
                            "title": "BM25",
                            "text": "BM25 ranks passages by term frequency and inverse document frequency.",
                        },
                        {
                            "doc_id": "doc_cache",
                            "title": "Semantic Cache",
                            "text": "Semantic cache reuses embeddings to avoid duplicate LLM generation cost.",
                        },
                    ]
                },
            )
            self.assertEqual(ing.status_code, 200)
            self.assertEqual(ing.json()["total_chunks"], 2)

            # First query -> MISS + FAST
            q1 = client.post("/query", json={"query": "What is BM25?"})
            self.assertEqual(q1.status_code, 200)
            body1 = q1.json()
            self.assertEqual(body1["cache_status"], "miss")
            self.assertEqual(body1["route_decision"]["tier"], "fast")

            # Repeat query -> HIT + CACHE
            q2 = client.post("/query", json={"query": "What is BM25?"})
            self.assertEqual(q2.status_code, 200)
            self.assertEqual(q2.json()["cache_status"], "hit")

            # Metrics & traces & clear cache
            metrics = client.get("/metrics").json()
            self.assertEqual(metrics["total_queries"], 2)
            self.assertAlmostEqual(metrics["cache_hit_rate"], 0.5)

            traces = client.get("/traces?limit=5").json()
            self.assertEqual(len(traces), 2)

            cleared = client.post("/cache/clear").json()
            self.assertEqual(cleared["cleared_entries"], 1)

            # Trigger eval run via API using a temp golden eval JSONL
            eval_file = Path(tmpdir) / "golden.jsonl"
            case = EvalCase(
                case_id="e1",
                query="What is BM25?",
                ground_truth_answer="Term frequency ranking function",
                relevant_doc_ids=["doc_bm25"],
                difficulty="simple",
            )
            eval_file.write_text(case.model_dump_json() + "\n", encoding="utf-8")

            ev = client.post(
                "/eval/run",
                json={
                    "config_name": "api_test_eval",
                    "retrieval_mode": "hybrid_rerank",
                    "k": 2,
                    "limit": 1,
                    "eval_path": str(eval_file),
                },
            )
            self.assertEqual(ev.status_code, 200)
            self.assertEqual(ev.json()["config_name"], "api_test_eval")
            self.assertEqual(len(client.get("/eval/runs").json()), 1)


if __name__ == "__main__":
    unittest.main()
