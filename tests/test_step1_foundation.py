"""Step 1 unit tests: config, schemas, prompt registry, cost calculator, and telemetry."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag_router.config import load_settings
from rag_router.prompts import PromptRegistry
from rag_router.schemas import (
    CacheStatus,
    EvalCaseResult,
    EvalRunSummary,
    ModelTier,
    QueryTrace,
    RouteDecision,
    StageLatenciesMs,
    TokenUsage,
)
from rag_router.telemetry import CostCalculator, TelemetryStore, compute_percentile


class TestStep1Foundation(unittest.TestCase):
    def test_load_settings_and_env_override(self) -> None:
        os.environ["RAG_ROUTER_OLLAMA__FAST_MODEL"] = "qwen2.5:3b"
        try:
            settings = load_settings()
            self.assertEqual(settings.ollama.fast_model, "qwen2.5:3b")
            self.assertEqual(settings.retrieval.rerank_top_k, 3)
            self.assertAlmostEqual(settings.cache.similarity_threshold, 0.92)
        finally:
            del os.environ["RAG_ROUTER_OLLAMA__FAST_MODEL"]

    def test_prompt_registry_rendering_and_hash(self) -> None:
        registry = PromptRegistry()
        v2 = registry.get("rag_qa_v2_strict")
        rendered = v2.render_user(context="[doc1] Water boils at 100C.", query="When does water boil?")
        self.assertIn("[doc1] Water boils at 100C.", rendered)
        self.assertEqual(len(v2.content_hash), 8)
        with self.assertRaises(KeyError):
            registry.get("nonexistent_prompt")

    def test_cost_calculator_tiers(self) -> None:
        settings = load_settings()
        calc = CostCalculator(settings.pricing)
        usage = TokenUsage(prompt_tokens=1000, completion_tokens=500)

        fast_cost = calc.compute_cost_usd(ModelTier.FAST, usage)
        strong_cost = calc.compute_cost_usd(ModelTier.STRONG, usage)
        cache_cost = calc.compute_cost_usd(ModelTier.CACHE, TokenUsage())

        self.assertAlmostEqual(fast_cost, (1000 / 1e6) * 0.10 + (500 / 1e6) * 0.40)
        self.assertAlmostEqual(strong_cost, (1000 / 1e6) * 1.25 + (500 / 1e6) * 5.00)
        self.assertEqual(cache_cost, 0.0)
        self.assertGreater(strong_cost, fast_cost)

    def test_compute_percentile(self) -> None:
        self.assertEqual(compute_percentile([], 95), 0.0)
        self.assertEqual(compute_percentile([42.0], 95), 42.0)
        vals = [10.0, 20.0, 30.0, 40.0, 50.0]
        self.assertAlmostEqual(compute_percentile(vals, 50), 30.0)
        self.assertAlmostEqual(compute_percentile(vals, 95), 48.0)

    def test_telemetry_store_traces_and_eval_runs(self) -> None:
        settings = load_settings()
        calc = CostCalculator(settings.pricing)

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "telemetry.db"
            store = TelemetryStore(db_path)

            traces = [
                QueryTrace(
                    query="What is BM25?",
                    normalized_query="what is bm25?",
                    prompt_version="rag_qa_v2_strict",
                    cache_status=CacheStatus.MISS,
                    route_decision=RouteDecision(
                        tier=ModelTier.FAST,
                        model_name=settings.ollama.fast_model,
                        complexity_score=0.2,
                        reasons=["short_factual_query"],
                    ),
                    answer="BM25 is a lexical ranking function [doc1].",
                    latencies=StageLatenciesMs(total_ms=120.0),
                    token_usage=TokenUsage(prompt_tokens=600, completion_tokens=80),
                    cost_usd=calc.compute_cost_usd(ModelTier.FAST, TokenUsage(prompt_tokens=600, completion_tokens=80)),
                    baseline_strong_cost_usd=calc.compute_baseline_strong_cost_usd(
                        TokenUsage(prompt_tokens=600, completion_tokens=80)
                    ),
                ),
                QueryTrace(
                    query="What is BM25?",
                    normalized_query="what is bm25?",
                    prompt_version="rag_qa_v2_strict",
                    cache_status=CacheStatus.HIT,
                    cache_similarity=0.98,
                    route_decision=RouteDecision(
                        tier=ModelTier.CACHE,
                        model_name="semantic_cache",
                        complexity_score=0.0,
                        reasons=["cache_hit"],
                    ),
                    answer="BM25 is a lexical ranking function [doc1].",
                    latencies=StageLatenciesMs(cache_lookup_ms=6.0, total_ms=6.0),
                    token_usage=TokenUsage(),
                    cost_usd=0.0,
                    baseline_strong_cost_usd=calc.compute_baseline_strong_cost_usd(TokenUsage()),
                ),
            ]
            for tr in traces:
                store.log_trace(tr)

            summary = store.get_metrics_summary(prompt_version="rag_qa_v2_strict")
            self.assertEqual(summary["total_queries"], 2)
            self.assertAlmostEqual(summary["cache_hit_rate"], 0.5)
            self.assertAlmostEqual(summary["fast_tier_rate"], 0.5)
            self.assertGreater(summary["cost_reduction_pct"], 80.0)

            eval_summary = EvalRunSummary(
                config_name="hybrid_router_v1",
                prompt_version="rag_qa_v2_strict",
                k=5,
                total_cases=1,
                avg_precision_at_k=0.6,
                avg_recall_at_k=1.0,
                avg_mrr=1.0,
                avg_faithfulness=0.95,
                avg_answer_relevance=0.92,
                cache_hit_rate=0.0,
                fast_tier_rate=1.0,
                p50_latency_ms=120.0,
                p95_latency_ms=120.0,
                p99_latency_ms=120.0,
                total_cost_usd=traces[0].cost_usd,
                avg_cost_per_query_usd=traces[0].cost_usd,
                total_baseline_cost_usd=traces[0].baseline_strong_cost_usd,
                cost_reduction_pct_vs_baseline=91.0,
            )
            case_res = EvalCaseResult(
                case_id="case_1",
                precision_at_k=0.6,
                recall_at_k=1.0,
                mrr=1.0,
                faithfulness_score=0.95,
                answer_relevance_score=0.92,
                trace=traces[0],
            )
            store.log_eval_run(eval_summary, [case_res])
            runs = store.list_eval_runs()
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0].config_name, "hybrid_router_v1")


if __name__ == "__main__":
    unittest.main()
