"""Core Pydantic data contracts for documents, retrieval, routing, traces, and evaluation."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:12]}"


class ModelTier(str, Enum):
    FAST = "fast"
    STRONG = "strong"
    CACHE = "cache"


class CacheStatus(str, Enum):
    HIT = "hit"
    MISS = "miss"
    BYPASS = "bypass"


class Document(BaseModel):
    doc_id: str
    title: str = ""
    text: str
    source: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    chunk_index: int
    text: str
    title: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    chunk: Chunk
    bm25_score: float | None = None
    dense_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


class RouteDecision(BaseModel):
    tier: ModelTier
    model_name: str
    complexity_score: float = Field(ge=0.0, le=1.0)
    reasons: list[str] = Field(default_factory=list)


class StageLatenciesMs(BaseModel):
    cache_lookup_ms: float = 0.0
    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0
    routing_ms: float = 0.0
    generation_ms: float = 0.0
    total_ms: float = 0.0


class TokenUsage(BaseModel):
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class QueryRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=50)
    prompt_version: str | None = None
    bypass_cache: bool = False
    force_tier: ModelTier | None = None


class QueryTrace(BaseModel):
    query_id: str = Field(default_factory=lambda: new_id("qry"))
    timestamp: datetime = Field(default_factory=utc_now)
    query: str
    normalized_query: str = ""
    prompt_version: str
    cache_status: CacheStatus = CacheStatus.MISS
    cache_similarity: float | None = None
    route_decision: RouteDecision
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    answer: str
    latencies: StageLatenciesMs = Field(default_factory=StageLatenciesMs)
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    cost_usd: float = Field(default=0.0, ge=0.0)
    baseline_strong_cost_usd: float = Field(default=0.0, ge=0.0)


class EvalCase(BaseModel):
    case_id: str
    query: str
    ground_truth_answer: str
    relevant_doc_ids: list[str]
    difficulty: str = "unknown"  # e.g. "simple" | "complex"


class EvalCaseResult(BaseModel):
    case_id: str
    precision_at_k: float = Field(ge=0.0, le=1.0)
    recall_at_k: float = Field(ge=0.0, le=1.0)
    mrr: float = Field(ge=0.0, le=1.0)
    faithfulness_score: float = Field(ge=0.0, le=1.0)
    unsupported_claims: list[str] = Field(default_factory=list)
    answer_relevance_score: float = Field(ge=0.0, le=1.0)
    trace: QueryTrace


class EvalRunSummary(BaseModel):
    run_id: str = Field(default_factory=lambda: new_id("eval"))
    timestamp: datetime = Field(default_factory=utc_now)
    config_name: str
    prompt_version: str
    k: int
    total_cases: int
    avg_precision_at_k: float
    avg_recall_at_k: float
    avg_mrr: float
    avg_faithfulness: float
    avg_answer_relevance: float
    cache_hit_rate: float
    fast_tier_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    total_cost_usd: float
    avg_cost_per_query_usd: float
    total_baseline_cost_usd: float
    cost_reduction_pct_vs_baseline: float
