"""Step 2 unit tests: chunking, local corpus loading, hybrid retrieval, RRF, and index persistence."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag_router.config import RetrievalConfig
from rag_router.ingestion import chunk_document, chunk_documents, load_text_directory
from rag_router.retrieval import HashingEmbedder, HybridRetriever, LexicalOverlapReranker
from rag_router.schemas import Document


class TestStep2Retrieval(unittest.TestCase):
    def _sample_docs(self) -> list[Document]:
        return [
            Document(
                doc_id="doc_bm25",
                title="BM25 Lexical Retrieval",
                text=(
                    "BM25 is a bag-of-words retrieval function that ranks matching documents "
                    "according to term frequency and inverse document frequency with length normalization."
                ),
            ),
            Document(
                doc_id="doc_rerank",
                title="Cross-Encoder Reranking",
                text=(
                    "Cross-encoder rerankers jointly encode the query and candidate passage through "
                    "a transformer to produce calibrated relevance scores for top-k passages."
                ),
            ),
            Document(
                doc_id="doc_cache",
                title="Semantic Caching",
                text=(
                    "Semantic caching stores query embeddings alongside verified LLM responses so "
                    "paraphrased repeat queries return in single-digit milliseconds at zero token cost."
                ),
            ),
            Document(
                doc_id="doc_router",
                title="Model Routing",
                text=(
                    "Complexity-aware model routing sends simple factoid queries to a small fast LLM "
                    "and escalates multi-hop reasoning queries to a stronger model."
                ),
            ),
        ]

    def test_chunk_document_sliding_window(self) -> None:
        words = " ".join(f"word{i}" for i in range(120))
        doc = Document(doc_id="d1", title="Long Doc", text=words)
        chunks = chunk_document(doc, chunk_size_words=50, chunk_overlap_words=10)
        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0].chunk_id, "d1__c0")
        self.assertEqual(len(chunks[0].text.split()), 50)
        # Overlap check: last 10 words of chunk 0 == first 10 words of chunk 1
        self.assertEqual(chunks[0].text.split()[-10:], chunks[1].text.split()[:10])

    def test_load_text_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "architecture_notes.md"
            p.write_text("Hybrid search combines BM25 and dense vectors.", encoding="utf-8")
            docs = load_text_directory(tmpdir)
            self.assertEqual(len(docs), 1)
            self.assertEqual(docs[0].title, "architecture notes")

    def test_hybrid_retriever_modes_and_persistence(self) -> None:
        docs = self._sample_docs()
        chunks = chunk_documents(docs, chunk_size_words=100, chunk_overlap_words=10)
        retriever = HybridRetriever(
            retrieval_config=RetrievalConfig(bm25_top_k=4, dense_top_k=4, rerank_top_k=2),
            embedder=HashingEmbedder(dim=128),
            reranker=LexicalOverlapReranker(),
        )
        retriever.index_chunks(chunks)

        for mode in ("bm25", "dense", "hybrid", "hybrid_rerank"):
            hits, ret_ms, rerank_ms = retriever.retrieve(
                "How does semantic caching reduce token cost?",
                mode=mode,  # type: ignore[arg-type]
                top_k=2,
            )
            self.assertGreaterEqual(len(hits), 1)
            self.assertLessEqual(len(hits), 2)
            self.assertEqual(hits[0].chunk.doc_id, "doc_cache")
            self.assertGreaterEqual(ret_ms, 0.0)
            if mode == "hybrid_rerank":
                self.assertEqual(len(hits), 2)
                self.assertIsNotNone(hits[0].rerank_score)
                self.assertGreaterEqual(rerank_ms, 0.0)
            else:
                self.assertEqual(rerank_ms, 0.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            retriever.save(tmpdir)
            reloaded = HybridRetriever(
                retrieval_config=RetrievalConfig(bm25_top_k=4, dense_top_k=4, rerank_top_k=2),
                embedder=HashingEmbedder(dim=128),
                reranker=LexicalOverlapReranker(),
            )
            reloaded.load(tmpdir)
            hits, _, _ = reloaded.retrieve("What is BM25 retrieval?", mode="hybrid_rerank", top_k=2)
            self.assertEqual(hits[0].chunk.doc_id, "doc_bm25")


if __name__ == "__main__":
    unittest.main()
