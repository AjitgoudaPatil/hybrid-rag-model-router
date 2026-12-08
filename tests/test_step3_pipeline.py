"""Step 3 unit tests: semantic cache, complexity-aware router, and end-to-end RAGPipeline."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag_router.cache import SemanticCache
from rag_router.config import CacheConfig, RetrievalConfig, load_settings
from rag_router.ingestion import chunk_documents
from rag_router.llm import FakeLLMClient
from rag_router.pipeline import RAGPipeline
from rag_router.retrieval import HashingEmbedder, HybridRetriever, LexicalOverlapReranker
from rag_router.router import QueryRouter
from rag_router.schemas import CacheStatus, Document, ModelTier, QueryRequest
from rag_router.telemetry import TelemetryStore


class TestStep3Pipeline(unittest.TestCase):
    def _build_pipeline(self, tmpdir: str) -> tuple[RAGPipeline, FakeLLMClient, TelemetryStore]:
        settings = load_settings()
        settings.cache.similarity_threshold = 0.85
        docs = [
            Document(
                doc_id="doc_water",
                title="Water Properties",
                text="Water boils at 100 degrees Celsius at standard atmospheric pressure.",
            ),
            Document(
                doc_id="doc_alpha",
                title="Project Alpha",
                text="Project Alpha launched in 2021 in Seattle with a 12-person engineering team.",
            ),
            Document(
                doc_id="doc_beta",
                title="Project Beta",
                text="Project Beta launched in 2023 in Austin with a 28-person engineering team.",
            ),
        ]
        retriever = HybridRetriever(
            retrieval_config=RetrievalConfig(bm25_top_k=3, dense_top_k=3, rerank_top_k=2),
            embedder=HashingEmbedder(dim=128),
            reranker=LexicalOverlapReranker(),
        )
        retriever.index_chunks(chunk_documents(docs, chunk_size_words=100, chunk_overlap_words=10))
        llm = FakeLLMClient()
        store = TelemetryStore(Path(tmpdir) / "telemetry.db")
        pipeline = RAGPipeline(
            settings=settings,
            retriever=retriever,
            llm_client=llm,
            telemetry=store,
        )
        return pipeline, llm, store

    def test_semantic_cache_isolation_and_lru(self) -> None:
        embedder = HashingEmbedder(dim=64)
        cache = SemanticCache(CacheConfig(similarity_threshold=0.90, max_entries=2))
        q1_vec = embedder.embed_query("What is the boiling point of water?")
        cache.put("What is the boiling point of water?", q1_vec, "rag_qa_v1", "hybrid_rerank", "100C", [])

        # Same prompt version hits; different prompt version misses.
        hit = cache.lookup("What is the boiling point of water?", q1_vec, "rag_qa_v1", "hybrid_rerank")
        self.assertIsNotNone(hit)
        self.assertEqual(hit.entry.answer, "100C")
        miss_prompt = cache.lookup("What is the boiling point of water?", q1_vec, "rag_qa_v2_strict", "hybrid_rerank")
        self.assertIsNone(miss_prompt)

        # LRU eviction with max_entries=2
        v2 = embedder.embed_query("Who founded Python?")
        v3 = embedder.embed_query("What is BM25?")
        cache.put("Who founded Python?", v2, "rag_qa_v1", "hybrid_rerank", "Guido", [])
        cache.put("What is BM25?", v3, "rag_qa_v1", "hybrid_rerank", "Ranking fn", [])
        self.assertEqual(len(cache), 2)
        self.assertIsNone(cache.lookup("What is the boiling point of water?", q1_vec, "rag_qa_v1", "hybrid_rerank"))

    def test_router_simple_vs_complex(self) -> None:
        settings = load_settings()
        router = QueryRouter(settings.router, settings.ollama)

        simple_decision = router.route("What temperature does water boil?", [])
        self.assertEqual(simple_decision.tier, ModelTier.FAST)

        complex_decision = router.route(
            "Compare Project Alpha and Project Beta in Seattle and Austin and explain why their team sizes differ?",
            [],
        )
        self.assertEqual(complex_decision.tier, ModelTier.STRONG)
        self.assertGreaterEqual(complex_decision.complexity_score, settings.router.complexity_threshold)

    def test_pipeline_routing_caching_and_telemetry(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pipeline, llm, store = self._build_pipeline(tmpdir)

            # 1. Simple query -> FAST tier, cache MISS
            t1 = pipeline.answer_query(QueryRequest(query="At what temperature does water boil?"))
            self.assertEqual(t1.cache_status, CacheStatus.MISS)
            self.assertEqual(t1.route_decision.tier, ModelTier.FAST)
            self.assertGreater(t1.cost_usd, 0.0)
            self.assertLess(t1.cost_usd, t1.baseline_strong_cost_usd)
            self.assertEqual(len(llm.calls), 1)

            # 2. Repeat simple query -> CACHE HIT, 0 LLM calls, 0 cost
            t2 = pipeline.answer_query(QueryRequest(query="At what temperature does water boil?"))
            self.assertEqual(t2.cache_status, CacheStatus.HIT)
            self.assertEqual(t2.route_decision.tier, ModelTier.CACHE)
            self.assertEqual(t2.cost_usd, 0.0)
            self.assertEqual(len(llm.calls), 1)

            # 3. Complex query -> STRONG tier
            t3 = pipeline.answer_query(
                QueryRequest(
                    query="Compare Project Alpha in Seattle and Project Beta in Austin and explain which has more engineers?",
                )
            )
            self.assertEqual(t3.cache_status, CacheStatus.MISS)
            self.assertEqual(t3.route_decision.tier, ModelTier.STRONG)
            self.assertEqual(len(llm.calls), 2)

            summary = store.get_metrics_summary()
            self.assertEqual(summary["total_queries"], 3)
            self.assertAlmostEqual(summary["cache_hit_rate"], round(1 / 3, 4))
            self.assertGreater(summary["cost_reduction_pct"], 30.0)


if __name__ == "__main__":
    unittest.main()
