"""Hybrid retrieval engine: BM25 sparse search, dense embeddings, RRF fusion, and reranking."""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Literal, Protocol

import numpy as np

from .config import EmbeddingsConfig, RetrievalConfig
from .schemas import Chunk, RetrievedChunk

RetrievalMode = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize_bm25(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class Embedder(Protocol):
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        ...

    def embed_query(self, query: str) -> np.ndarray:
        ...


class SentenceTransformerEmbedder:
    """Lazy-loaded local SentenceTransformer embedder producing L2-normalized vectors."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", device: str = "auto") -> None:
        self.model_name = model_name
        self.device = None if device == "auto" else device
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            try:
                self._model = SentenceTransformer(
                    self.model_name,
                    device=self.device,
                    local_files_only=True,
                )
            except Exception:
                self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        model = self._get_model()
        vectors = model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])[0]


class HashingEmbedder:
    """Deterministic zero-download embedder for fast offline unit tests."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = tokenize_bm25(text)
        for tok in tokens:
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._encode_one(t) for t in texts], axis=0)

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode_one(query)


class Reranker(Protocol):
    def rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        ...


class FlashRankReranker:
    """Local cross-encoder reranker backed by FlashRank."""

    def __init__(
        self,
        model_name: str = "ms-marco-MiniLM-L-12-v2",
        cache_dir: str | Path = "data/models",
    ) -> None:
        self.model_name = model_name
        self.cache_dir = str(cache_dir)
        self._ranker = None

    def _get_ranker(self):
        if self._ranker is None:
            from flashrank import Ranker

            Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
            self._ranker = Ranker(model_name=self.model_name, cache_dir=self.cache_dir)
        return self._ranker

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        if not candidates or top_k <= 0:
            return []
        from flashrank import RerankRequest

        ranker = self._get_ranker()
        by_id = {c.chunk.chunk_id: c for c in candidates}
        passages = [{"id": c.chunk.chunk_id, "text": c.chunk.text} for c in candidates]
        results = ranker.rerank(RerankRequest(query=query, passages=passages))

        reranked: list[RetrievedChunk] = []
        for item in results[:top_k]:
            cid = str(item["id"])
            orig = by_id[cid]
            reranked.append(
                orig.model_copy(update={"rerank_score": round(float(item["score"]), 6)})
            )
        return reranked


class LexicalOverlapReranker:
    """Deterministic lightweight reranker for offline tests."""

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        if not candidates or top_k <= 0:
            return []
        q_tokens = set(tokenize_bm25(query))
        q_lower = query.lower().strip()
        scored: list[RetrievedChunk] = []
        for cand in candidates:
            c_tokens = set(tokenize_bm25(cand.chunk.text))
            overlap = len(q_tokens & c_tokens) / max(len(q_tokens), 1)
            phrase_bonus = 0.25 if q_lower and q_lower in cand.chunk.text.lower() else 0.0
            base = cand.rrf_score or 0.0
            score = round(overlap + phrase_bonus + base, 6)
            scored.append(cand.model_copy(update={"rerank_score": score}))
        scored.sort(key=lambda item: item.rerank_score or 0.0, reverse=True)
        return scored[:top_k]


class HybridRetriever:
    """Combines BM25, dense cosine similarity, RRF fusion, and cross-encoder reranking."""

    def __init__(
        self,
        retrieval_config: RetrievalConfig | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        embeddings_config: EmbeddingsConfig | None = None,
    ) -> None:
        self.config = retrieval_config or RetrievalConfig()
        emb_cfg = embeddings_config or EmbeddingsConfig()
        self.embedder: Embedder = embedder or SentenceTransformerEmbedder(
            model_name=emb_cfg.model_name,
            device=emb_cfg.device,
        )
        self.reranker: Reranker = reranker or FlashRankReranker(
            model_name=emb_cfg.reranker_model,
        )
        self.chunks: list[Chunk] = []
        self._bm25 = None
        self._embeddings: np.ndarray = np.zeros((0, 0), dtype=np.float32)

    def index_chunks(self, chunks: list[Chunk]) -> None:
        from rank_bm25 import BM25Okapi

        self.chunks = list(chunks)
        if not self.chunks:
            self._bm25 = None
            self._embeddings = np.zeros((0, 0), dtype=np.float32)
            return

        tokenized = [tokenize_bm25(c.text) for c in self.chunks]
        self._bm25 = BM25Okapi(tokenized)
        self._embeddings = self.embedder.embed_texts([c.text for c in self.chunks])

    def save(self, index_dir: str | Path) -> Path:
        out_dir = Path(index_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
            for chunk in self.chunks:
                f.write(chunk.model_dump_json() + "\n")
        np.save(out_dir / "embeddings.npy", self._embeddings)
        meta = {"num_chunks": len(self.chunks)}
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out_dir

    def load(self, index_dir: str | Path) -> None:
        from rank_bm25 import BM25Okapi

        in_dir = Path(index_dir)
        chunks_path = in_dir / "chunks.jsonl"
        emb_path = in_dir / "embeddings.npy"
        if not chunks_path.exists() or not emb_path.exists():
            raise FileNotFoundError(f"Index artifacts missing in {in_dir}")

        with chunks_path.open("r", encoding="utf-8") as f:
            self.chunks = [Chunk.model_validate_json(line) for line in f if line.strip()]
        self._embeddings = np.load(emb_path)
        if self.chunks:
            tokenized = [tokenize_bm25(c.text) for c in self.chunks]
            self._bm25 = BM25Okapi(tokenized)
        else:
            self._bm25 = None

    def _bm25_search(self, query: str, limit: int) -> list[tuple[int, float]]:
        if self._bm25 is None or not self.chunks:
            return []
        scores = self._bm25.get_scores(tokenize_bm25(query))
        top_indices = np.argsort(scores)[::-1][:limit]
        return [(int(idx), float(scores[idx])) for idx in top_indices if scores[idx] > 0.0]

    def _dense_search(
        self,
        query: str,
        limit: int,
        query_embedding: np.ndarray | None = None,
    ) -> list[tuple[int, float]]:
        if self._embeddings.size == 0 or not self.chunks:
            return []
        q_vec = query_embedding if query_embedding is not None else self.embedder.embed_query(query)
        scores = self._embeddings @ q_vec
        top_indices = np.argsort(scores)[::-1][:limit]
        return [(int(idx), float(scores[idx])) for idx in top_indices]

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int | None = None,
        query_embedding: np.ndarray | None = None,
    ) -> tuple[list[RetrievedChunk], float, float]:
        """Run retrieval and optional cross-encoder reranking.

        Returns (retrieved_chunks, retrieval_ms, rerank_ms).
        """
        if not self.chunks:
            return [], 0.0, 0.0

        final_k = top_k or self.config.rerank_top_k
        t0 = time.perf_counter()

        bm25_hits = (
            self._bm25_search(query, self.config.bm25_top_k)
            if mode in {"bm25", "hybrid", "hybrid_rerank"}
            else []
        )
        dense_hits = (
            self._dense_search(query, self.config.dense_top_k, query_embedding=query_embedding)
            if mode in {"dense", "hybrid", "hybrid_rerank"}
            else []
        )

        if mode == "bm25":
            results = [
                RetrievedChunk(chunk=self.chunks[idx], bm25_score=round(score, 6))
                for idx, score in bm25_hits[:final_k]
            ]
            retrieval_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return results, retrieval_ms, 0.0

        if mode == "dense":
            results = [
                RetrievedChunk(chunk=self.chunks[idx], dense_score=round(score, 6))
                for idx, score in dense_hits[:final_k]
            ]
            retrieval_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return results, retrieval_ms, 0.0

        # Reciprocal Rank Fusion (RRF) across sparse and dense rankings.
        bm25_map = {idx: (rank + 1, score) for rank, (idx, score) in enumerate(bm25_hits)}
        dense_map = {idx: (rank + 1, score) for rank, (idx, score) in enumerate(dense_hits)}
        candidate_indices = set(bm25_map) | set(dense_map)

        fused: list[RetrievedChunk] = []
        rrf_k = self.config.rrf_k
        for idx in candidate_indices:
            rrf_score = 0.0
            bm25_score = None
            dense_score = None
            if idx in bm25_map:
                rank, bm25_score = bm25_map[idx]
                rrf_score += 1.0 / (rrf_k + rank)
            if idx in dense_map:
                rank, dense_score = dense_map[idx]
                rrf_score += 1.0 / (rrf_k + rank)

            fused.append(
                RetrievedChunk(
                    chunk=self.chunks[idx],
                    bm25_score=round(bm25_score, 6) if bm25_score is not None else None,
                    dense_score=round(dense_score, 6) if dense_score is not None else None,
                    rrf_score=round(rrf_score, 6),
                )
            )

        fused.sort(key=lambda item: item.rrf_score or 0.0, reverse=True)
        retrieval_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        if mode == "hybrid":
            return fused[:final_k], retrieval_ms, 0.0

        # Rerank top fused candidates (up to max of bm25/dense pool or 25).
        rerank_pool = fused[: max(final_k * 4, 20)]
        t_rerank = time.perf_counter()
        reranked = self.reranker.rerank(query, rerank_pool, top_k=final_k)
        rerank_ms = round((time.perf_counter() - t_rerank) * 1000.0, 3)
        return reranked, retrieval_ms, rerank_ms
