"""End-to-end Self-Evaluating RAG & Model Router execution pipeline."""

from __future__ import annotations

import time

from .cache import SemanticCache, normalize_query
from .config import Settings
from .llm import LLMClient, OllamaClient
from .prompts import PromptRegistry
from .retrieval import HybridRetriever, RetrievalMode
from .router import QueryRouter
from .schemas import (
    CacheStatus,
    ModelTier,
    QueryRequest,
    QueryTrace,
    RetrievedChunk,
    RouteDecision,
    StageLatenciesMs,
    TokenUsage,
)
from .telemetry import CostCalculator, TelemetryStore


def format_context(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "(No matching passages retrieved.)"
    lines: list[str] = []
    for item in chunks:
        c = item.chunk
        header = f"[{c.doc_id}]"
        if c.title:
            header += f" ({c.title})"
        lines.append(f"{header}\n{c.text}")
    return "\n\n".join(lines)


class RAGPipeline:
    """Orchestrates semantic cache, hybrid retrieval, reranking, routing, generation, and telemetry."""

    def __init__(
        self,
        settings: Settings,
        retriever: HybridRetriever,
        llm_client: LLMClient | None = None,
        cache: SemanticCache | None = None,
        router: QueryRouter | None = None,
        prompts: PromptRegistry | None = None,
        telemetry: TelemetryStore | None = None,
    ) -> None:
        self.settings = settings
        self.retriever = retriever
        self.llm: LLMClient = llm_client or OllamaClient(settings.ollama)
        self.cache = cache or SemanticCache(settings.cache)
        self.router = router or QueryRouter(settings.router, settings.ollama)
        self.prompts = prompts or PromptRegistry()
        self.telemetry = telemetry or TelemetryStore(settings.storage.sqlite_path)
        self.cost_calculator = CostCalculator(settings.pricing)

    def answer_query(
        self,
        request: QueryRequest,
        retrieval_mode: RetrievalMode = "hybrid_rerank",
        log_telemetry: bool = True,
    ) -> QueryTrace:
        t_start = time.perf_counter()
        prompt_version = request.prompt_version or self.settings.router.default_prompt_version
        prompt_tpl = self.prompts.get(prompt_version)
        norm_q = normalize_query(request.query)
        # A forced tier is an explicit request to evaluate that model. A semantic
        # cache hit would skip retrieval and generation, making the override moot.
        bypass_cache = request.bypass_cache or request.force_tier is not None

        # Compute query embedding once so both cache lookup and dense search reuse it.
        q_embedding = None
        if self.cache.config.enabled or retrieval_mode in {"dense", "hybrid", "hybrid_rerank"}:
            q_embedding = self.retriever.embedder.embed_query(request.query)

        # 1. Semantic cache lookup
        cache_lookup_ms = 0.0
        if not bypass_cache and self.cache.config.enabled and q_embedding is not None:
            t_cache = time.perf_counter()
            cache_hit = self.cache.lookup(
                query=request.query,
                query_embedding=q_embedding,
                prompt_version=prompt_version,
                retrieval_mode=retrieval_mode,
            )
            cache_lookup_ms = round((time.perf_counter() - t_cache) * 1000.0, 3)
            if cache_hit is not None:
                total_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
                usage = TokenUsage()
                trace = QueryTrace(
                    query=request.query,
                    normalized_query=norm_q,
                    prompt_version=prompt_version,
                    cache_status=CacheStatus.HIT,
                    cache_similarity=cache_hit.similarity,
                    route_decision=RouteDecision(
                        tier=ModelTier.CACHE,
                        model_name="semantic_cache",
                        complexity_score=0.0,
                        reasons=["semantic_cache_hit"],
                    ),
                    retrieved_chunks=cache_hit.entry.retrieved_chunks,
                    answer=cache_hit.entry.answer,
                    latencies=StageLatenciesMs(
                        cache_lookup_ms=cache_hit.lookup_ms,
                        total_ms=total_ms,
                    ),
                    token_usage=usage,
                    cost_usd=0.0,
                    baseline_strong_cost_usd=self.cost_calculator.compute_baseline_strong_cost_usd(usage),
                )
                if log_telemetry:
                    self.telemetry.log_trace(trace)
                return trace

        cache_status = CacheStatus.BYPASS if (bypass_cache or not self.cache.config.enabled) else CacheStatus.MISS

        # 2. Hybrid retrieval + reranking
        retrieved_chunks, retrieval_ms, rerank_ms = self.retriever.retrieve(
            query=request.query,
            mode=retrieval_mode,
            top_k=request.top_k,
            query_embedding=q_embedding,
        )

        # 3. Complexity-aware routing
        t_route = time.perf_counter()
        decision = self.router.route(
            query=request.query,
            retrieved_chunks=retrieved_chunks,
            force_tier=request.force_tier,
        )
        routing_ms = round((time.perf_counter() - t_route) * 1000.0, 3)

        # 4. Prompt rendering & LLM generation
        context_text = format_context(retrieved_chunks)
        user_prompt = prompt_tpl.render_user(context=context_text, query=request.query)
        llm_resp = self.llm.generate(
            model=decision.model_name,
            system_prompt=prompt_tpl.system_prompt,
            user_prompt=user_prompt,
            temperature=self.settings.ollama.temperature,
            max_tokens=self.settings.ollama.max_tokens,
        )

        usage = TokenUsage(
            prompt_tokens=llm_resp.prompt_tokens,
            completion_tokens=llm_resp.completion_tokens,
        )
        cost_usd = self.cost_calculator.compute_cost_usd(decision.tier, usage)
        baseline_cost_usd = self.cost_calculator.compute_baseline_strong_cost_usd(usage)

        # Populate semantic cache on miss (even if bypass_cache was false).
        if not bypass_cache and self.cache.config.enabled and q_embedding is not None:
            self.cache.put(
                query=request.query,
                query_embedding=q_embedding,
                prompt_version=prompt_version,
                retrieval_mode=retrieval_mode,
                answer=llm_resp.text,
                retrieved_chunks=retrieved_chunks,
            )

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
        trace = QueryTrace(
            query=request.query,
            normalized_query=norm_q,
            prompt_version=prompt_version,
            cache_status=cache_status,
            route_decision=decision,
            retrieved_chunks=retrieved_chunks,
            answer=llm_resp.text,
            latencies=StageLatenciesMs(
                cache_lookup_ms=cache_lookup_ms,
                retrieval_ms=retrieval_ms,
                rerank_ms=rerank_ms,
                routing_ms=routing_ms,
                generation_ms=llm_resp.generation_ms,
                total_ms=total_ms,
            ),
            token_usage=usage,
            cost_usd=cost_usd,
            baseline_strong_cost_usd=baseline_cost_usd,
        )
        if log_telemetry:
            self.telemetry.log_trace(trace)
        return trace
