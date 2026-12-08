"""Cost calculation and SQLite telemetry store for latency, tokens, and eval runs."""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import Any

from .config import PricingConfig, TierPricing
from .schemas import CacheStatus, EvalCaseResult, EvalRunSummary, ModelTier, QueryTrace, TokenUsage


def compute_percentile(values: list[float], percentile: float) -> float:
    """Compute linear-interpolated percentile (0-100) for a list of numbers."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (percentile / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(ordered[low])
    weight = rank - low
    return float(ordered[low] * (1.0 - weight) + ordered[high] * weight)


class CostCalculator:
    """Computes actual and strong-baseline USD cost from token usage and model tier."""

    def __init__(self, pricing: PricingConfig) -> None:
        self._tier_pricing: dict[ModelTier, TierPricing] = {
            ModelTier.FAST: pricing.fast,
            ModelTier.STRONG: pricing.strong,
            ModelTier.CACHE: TierPricing(input_per_1m_usd=0.0, output_per_1m_usd=0.0),
        }

    def compute_cost_usd(self, tier: ModelTier, usage: TokenUsage) -> float:
        rates = self._tier_pricing[tier]
        input_cost = (usage.prompt_tokens / 1_000_000.0) * rates.input_per_1m_usd
        output_cost = (usage.completion_tokens / 1_000_000.0) * rates.output_per_1m_usd
        return round(input_cost + output_cost, 8)

    def compute_baseline_strong_cost_usd(
        self,
        usage: TokenUsage,
        estimated_prompt_tokens: int = 800,
        estimated_completion_tokens: int = 120,
    ) -> float:
        """Compute hypothetical cost if served uncached by the strong tier.

        When a request is a semantic cache hit (0 tokens spent), uses a conservative
        average RAG token footprint unless actual tokens were recorded.
        """
        effective_usage = usage
        if usage.total_tokens == 0:
            effective_usage = TokenUsage(
                prompt_tokens=estimated_prompt_tokens,
                completion_tokens=estimated_completion_tokens,
            )
        return self.compute_cost_usd(ModelTier.STRONG, effective_usage)


class TelemetryStore:
    """SQLite-backed observability store for query traces and evaluation runs."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS query_traces (
                    query_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    query TEXT NOT NULL,
                    normalized_query TEXT NOT NULL,
                    prompt_version TEXT NOT NULL,
                    cache_status TEXT NOT NULL,
                    cache_similarity REAL,
                    tier TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    complexity_score REAL NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    total_ms REAL NOT NULL,
                    cost_usd REAL NOT NULL,
                    baseline_strong_cost_usd REAL NOT NULL,
                    payload_json TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_traces_prompt_ts
                    ON query_traces (prompt_version, timestamp DESC);

                CREATE TABLE IF NOT EXISTS eval_runs (
                    run_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    config_name TEXT NOT NULL,
                    prompt_version TEXT NOT NULL,
                    total_cases INTEGER NOT NULL,
                    avg_precision_at_k REAL NOT NULL,
                    avg_recall_at_k REAL NOT NULL,
                    avg_mrr REAL NOT NULL,
                    avg_faithfulness REAL NOT NULL,
                    avg_answer_relevance REAL NOT NULL,
                    cache_hit_rate REAL NOT NULL,
                    fast_tier_rate REAL NOT NULL,
                    p50_latency_ms REAL NOT NULL,
                    p95_latency_ms REAL NOT NULL,
                    p99_latency_ms REAL NOT NULL,
                    total_cost_usd REAL NOT NULL,
                    cost_reduction_pct_vs_baseline REAL NOT NULL,
                    summary_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS eval_case_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL REFERENCES eval_runs(run_id) ON DELETE CASCADE,
                    case_id TEXT NOT NULL,
                    precision_at_k REAL NOT NULL,
                    recall_at_k REAL NOT NULL,
                    mrr REAL NOT NULL,
                    faithfulness_score REAL NOT NULL,
                    answer_relevance_score REAL NOT NULL,
                    payload_json TEXT NOT NULL
                );
                """
            )

    def log_trace(self, trace: QueryTrace) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO query_traces (
                    query_id, timestamp, query, normalized_query, prompt_version,
                    cache_status, cache_similarity, tier, model_name, complexity_score,
                    prompt_tokens, completion_tokens, total_ms, cost_usd,
                    baseline_strong_cost_usd, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace.query_id,
                    trace.timestamp.isoformat(),
                    trace.query,
                    trace.normalized_query,
                    trace.prompt_version,
                    trace.cache_status.value,
                    trace.cache_similarity,
                    trace.route_decision.tier.value,
                    trace.route_decision.model_name,
                    trace.route_decision.complexity_score,
                    trace.token_usage.prompt_tokens,
                    trace.token_usage.completion_tokens,
                    trace.latencies.total_ms,
                    trace.cost_usd,
                    trace.baseline_strong_cost_usd,
                    trace.model_dump_json(),
                ),
            )

    def get_recent_traces(self, limit: int = 50) -> list[QueryTrace]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM query_traces ORDER BY timestamp DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [QueryTrace.model_validate_json(row["payload_json"]) for row in rows]

    def get_metrics_summary(
        self,
        prompt_version: str | None = None,
        last_n: int | None = None,
    ) -> dict[str, Any]:
        sql = (
            "SELECT cache_status, tier, total_ms, prompt_tokens, completion_tokens, "
            "cost_usd, baseline_strong_cost_usd FROM query_traces"
        )
        params: list[Any] = []
        if prompt_version is not None:
            sql += " WHERE prompt_version = ?"
            params.append(prompt_version)
        sql += " ORDER BY timestamp DESC"
        if last_n is not None:
            sql += " LIMIT ?"
            params.append(last_n)

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        total = len(rows)
        if total == 0:
            return {
                "total_queries": 0,
                "cache_hit_rate": 0.0,
                "fast_tier_rate": 0.0,
                "strong_tier_rate": 0.0,
                "p50_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
                "p99_latency_ms": 0.0,
                "total_tokens": 0,
                "total_cost_usd": 0.0,
                "total_baseline_cost_usd": 0.0,
                "cost_reduction_pct": 0.0,
            }

        latencies = [float(r["total_ms"]) for r in rows]
        cache_hits = sum(1 for r in rows if r["cache_status"] == CacheStatus.HIT.value)
        fast_count = sum(1 for r in rows if r["tier"] == ModelTier.FAST.value)
        strong_count = sum(1 for r in rows if r["tier"] == ModelTier.STRONG.value)
        total_tokens = sum(int(r["prompt_tokens"]) + int(r["completion_tokens"]) for r in rows)
        total_cost = sum(float(r["cost_usd"]) for r in rows)
        total_baseline = sum(float(r["baseline_strong_cost_usd"]) for r in rows)
        reduction_pct = (
            ((total_baseline - total_cost) / total_baseline) * 100.0
            if total_baseline > 0
            else 0.0
        )

        return {
            "total_queries": total,
            "cache_hit_rate": round(cache_hits / total, 4),
            "fast_tier_rate": round(fast_count / total, 4),
            "strong_tier_rate": round(strong_count / total, 4),
            "p50_latency_ms": round(compute_percentile(latencies, 50), 2),
            "p95_latency_ms": round(compute_percentile(latencies, 95), 2),
            "p99_latency_ms": round(compute_percentile(latencies, 99), 2),
            "total_tokens": total_tokens,
            "total_cost_usd": round(total_cost, 6),
            "total_baseline_cost_usd": round(total_baseline, 6),
            "cost_reduction_pct": round(reduction_pct, 2),
        }

    def log_eval_run(self, summary: EvalRunSummary, results: list[EvalCaseResult]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO eval_runs (
                    run_id, timestamp, config_name, prompt_version, total_cases,
                    avg_precision_at_k, avg_recall_at_k, avg_mrr, avg_faithfulness,
                    avg_answer_relevance, cache_hit_rate, fast_tier_rate,
                    p50_latency_ms, p95_latency_ms, p99_latency_ms, total_cost_usd,
                    cost_reduction_pct_vs_baseline, summary_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    summary.run_id,
                    summary.timestamp.isoformat(),
                    summary.config_name,
                    summary.prompt_version,
                    summary.total_cases,
                    summary.avg_precision_at_k,
                    summary.avg_recall_at_k,
                    summary.avg_mrr,
                    summary.avg_faithfulness,
                    summary.avg_answer_relevance,
                    summary.cache_hit_rate,
                    summary.fast_tier_rate,
                    summary.p50_latency_ms,
                    summary.p95_latency_ms,
                    summary.p99_latency_ms,
                    summary.total_cost_usd,
                    summary.cost_reduction_pct_vs_baseline,
                    summary.model_dump_json(),
                ),
            )
            conn.executemany(
                """
                INSERT INTO eval_case_results (
                    run_id, case_id, precision_at_k, recall_at_k, mrr,
                    faithfulness_score, answer_relevance_score, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        summary.run_id,
                        res.case_id,
                        res.precision_at_k,
                        res.recall_at_k,
                        res.mrr,
                        res.faithfulness_score,
                        res.answer_relevance_score,
                        res.model_dump_json(),
                    )
                    for res in results
                ],
            )

    def list_eval_runs(self, limit: int = 20) -> list[EvalRunSummary]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT summary_json FROM eval_runs ORDER BY timestamp DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [EvalRunSummary.model_validate_json(row["summary_json"]) for row in rows]
