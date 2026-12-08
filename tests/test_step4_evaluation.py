"""Step 4 unit tests: retrieval metrics, faithfulness judge, and EvaluationHarness."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag_router.config import RetrievalConfig, load_settings
from rag_router.evaluation import (
    EvalExperimentConfig,
    EvaluationHarness,
    RAGJudge,
    format_eval_markdown_report,
    lexical_faithfulness_fallback,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from rag_router.ingestion import chunk_documents
from rag_router.llm import FakeLLMClient
from rag_router.retrieval import HashingEmbedder, HybridRetriever, LexicalOverlapReranker
from rag_router.schemas import Chunk, Document, EvalCase, ModelTier, RetrievedChunk
from rag_router.telemetry import TelemetryStore


class TestStep4Evaluation(unittest.TestCase):
    def test_retrieval_metrics_dedup_and_scoring(self) -> None:
        chunks = [
            RetrievedChunk(chunk=Chunk(chunk_id="d1_c0", doc_id="d1", chunk_index=0, text="a")),
            RetrievedChunk(chunk=Chunk(chunk_id="d1_c1", doc_id="d1", chunk_index=1, text="b")),
            RetrievedChunk(chunk=Chunk(chunk_id="d2_c0", doc_id="d2", chunk_index=0, text="c")),
            RetrievedChunk(chunk=Chunk(chunk_id="d3_c0", doc_id="d3", chunk_index=0, text="d")),
        ]
        # Unique doc order: [d1, d2, d3]; relevant: [d2, d3]
        self.assertAlmostEqual(precision_at_k(chunks, ["d2", "d3"], k=2), 0.5)
        self.assertAlmostEqual(recall_at_k(chunks, ["d2", "d3"], k=2), 0.5)
        self.assertAlmostEqual(reciprocal_rank(chunks, ["d2", "d3"], k=3), 0.5)
        self.assertEqual(precision_at_k(chunks, ["d9"], k=3), 0.0)

    def test_judge_abstention_and_lexical_fallback(self) -> None:
        score_abstain, unsupported = lexical_faithfulness_fallback(
            "I cannot verify this from the provided context.",
            "Unrelated context.",
        )
        self.assertEqual(score_abstain, 1.0)
        self.assertEqual(unsupported, [])

        # Malformed LLM judge JSON triggers deterministic lexical fallback cleanly.
        bad_json_llm = FakeLLMClient(responses={"qwen2.5:7b": "not valid json output"})
        judge = RAGJudge(bad_json_llm, judge_model="qwen2.5:7b")
        score, claims = judge.score_faithfulness(
            "Water boils at 100 degrees Celsius.",
            "Water boils at 100 degrees Celsius at sea level.",
        )
        self.assertEqual(score, 1.0)
        self.assertEqual(claims, [])

    def test_evaluation_harness_and_comparison_report(self) -> None:
        settings = load_settings()
        docs = [
            Document(
                doc_id="doc_py",
                title="Python Language",
                text="Python was created by Guido van Rossum and released in 1991.",
            ),
            Document(
                doc_id="doc_rust",
                title="Rust Language",
                text="Rust emphasizes memory safety without garbage collection and appeared in 2010.",
            ),
            Document(
                doc_id="doc_go",
                title="Go Language",
                text="Go was designed at Google by Robert Griesemer, Rob Pike, and Ken Thompson.",
            ),
        ]
        retriever = HybridRetriever(
            retrieval_config=RetrievalConfig(bm25_top_k=3, dense_top_k=3, rerank_top_k=2),
            embedder=HashingEmbedder(dim=128),
            reranker=LexicalOverlapReranker(),
        )
        retriever.index_chunks(chunk_documents(docs, chunk_size_words=100, chunk_overlap_words=10))

        cases = [
            EvalCase(
                case_id="c1",
                query="Who created Python?",
                ground_truth_answer="Guido van Rossum",
                relevant_doc_ids=["doc_py"],
                difficulty="simple",
            ),
            EvalCase(
                case_id="c2",
                query="Compare Python and Rust release years and explain why Rust differs in memory management?",
                ground_truth_answer="Python 1991 vs Rust 2010 memory safety",
                relevant_doc_ids=["doc_py", "doc_rust"],
                difficulty="complex",
            ),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            store = TelemetryStore(Path(tmpdir) / "eval.db")
            harness = EvaluationHarness(
                settings=settings,
                retriever=retriever,
                llm_client=FakeLLMClient(),
                telemetry=store,
            )

            baseline_summary, _ = harness.run_eval(
                cases,
                EvalExperimentConfig(
                    config_name="baseline_strong",
                    retrieval_mode="dense",
                    prompt_version="rag_qa_v1",
                    k=2,
                    force_tier=ModelTier.STRONG,
                    use_cache=False,
                ),
            )
            routed_summary, results = harness.run_eval(
                cases,
                EvalExperimentConfig(
                    config_name="hybrid_routed",
                    retrieval_mode="hybrid_rerank",
                    prompt_version="rag_qa_v2_strict",
                    k=2,
                    force_tier=None,
                    use_cache=True,
                ),
            )

            self.assertEqual(len(results), 2)
            self.assertEqual(baseline_summary.fast_tier_rate, 0.0)
            self.assertGreater(routed_summary.fast_tier_rate, 0.0)
            self.assertGreater(routed_summary.cost_reduction_pct_vs_baseline, 30.0)
            self.assertEqual(len(store.list_eval_runs()), 2)

            md = format_eval_markdown_report([baseline_summary, routed_summary])
            self.assertIn("baseline_strong", md)
            self.assertIn("hybrid_routed", md)


if __name__ == "__main__":
    unittest.main()
