"""Embedding-based semantic cache with prompt-version isolation, TTL, and LRU eviction."""

from __future__ import annotations

import re
import time
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from .config import CacheConfig
from .schemas import RetrievedChunk

_WS_RE = re.compile(r"\s+")


def normalize_query(query: str) -> str:
    return _WS_RE.sub(" ", query.strip().lower())


@dataclass
class CacheEntry:
    key: str
    query: str
    normalized_query: str
    prompt_version: str
    retrieval_mode: str
    embedding: np.ndarray
    answer: str
    retrieved_chunks: list[RetrievedChunk]
    created_at: float


@dataclass
class CacheLookupResult:
    entry: CacheEntry
    similarity: float
    lookup_ms: float


class SemanticCache:
    """In-memory semantic cache keyed by prompt_version + retrieval_mode + query embedding."""

    def __init__(self, config: CacheConfig | None = None) -> None:
        self.config = config or CacheConfig()
        self._entries: OrderedDict[str, CacheEntry] = OrderedDict()

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        self._entries.clear()

    def _is_expired(self, entry: CacheEntry, now: float) -> bool:
        if self.config.ttl_seconds <= 0:
            return False
        return (now - entry.created_at) > self.config.ttl_seconds

    def _evict_expired(self, now: float) -> None:
        expired_keys = [k for k, v in self._entries.items() if self._is_expired(v, now)]
        for k in expired_keys:
            del self._entries[k]

    def lookup(
        self,
        query: str,
        query_embedding: np.ndarray,
        prompt_version: str,
        retrieval_mode: str = "hybrid_rerank",
    ) -> CacheLookupResult | None:
        if not self.config.enabled or not self._entries:
            return None

        t0 = time.perf_counter()
        now = time.time()
        self._evict_expired(now)

        norm_q = normalize_query(query)
        best_entry: CacheEntry | None = None
        best_sim = -1.0

        # Check exact normalized match first, otherwise compute cosine similarity.
        for entry in self._entries.values():
            if entry.prompt_version != prompt_version or entry.retrieval_mode != retrieval_mode:
                continue
            if entry.normalized_query == norm_q:
                best_entry = entry
                best_sim = 1.0
                break
            sim = float(np.dot(entry.embedding, query_embedding))
            if sim > best_sim:
                best_sim = sim
                best_entry = entry

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if best_entry is not None and best_sim >= self.config.similarity_threshold:
            self._entries.move_to_end(best_entry.key)
            return CacheLookupResult(
                entry=best_entry,
                similarity=round(min(max(best_sim, 0.0), 1.0), 6),
                lookup_ms=elapsed_ms,
            )
        return None

    def put(
        self,
        query: str,
        query_embedding: np.ndarray,
        prompt_version: str,
        retrieval_mode: str,
        answer: str,
        retrieved_chunks: list[RetrievedChunk],
    ) -> None:
        if not self.config.enabled:
            return

        now = time.time()
        self._evict_expired(now)
        norm_q = normalize_query(query)
        key = f"{prompt_version}::{retrieval_mode}::{norm_q}"

        entry = CacheEntry(
            key=key,
            query=query,
            normalized_query=norm_q,
            prompt_version=prompt_version,
            retrieval_mode=retrieval_mode,
            embedding=np.asarray(query_embedding, dtype=np.float32),
            answer=answer,
            retrieved_chunks=list(retrieved_chunks),
            created_at=now,
        )
        if key in self._entries:
            self._entries.move_to_end(key)
        self._entries[key] = entry

        while len(self._entries) > self.config.max_entries:
            self._entries.popitem(last=False)
