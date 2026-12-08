"""Automated evaluation harness: Precision/Recall@k, MRR, faithfulness judge, and A/B comparison."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .cache import SemanticCache
from .config import CacheConfig, Settings
from .llm import LLMClient, OllamaClient
from .pipeline import RAGPipeline, format_context
from .prompts import PromptRegistry
from .retrieval import HybridRetriever, RetrievalMode
from .router import QueryRouter
from .schemas import (
    EvalCase,
    EvalCaseResult,
    EvalRunSummary,
    ModelTier,
    QueryRequest,
    RetrievedChunk,
)
from .telemetry import TelemetryStore, compute_percentile

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "of",
    "to", "for", "and", "or", "by", "with", "that", "this", "it", "as", "from",
}


def _dedupe_doc_ids(chunks: list[RetrievedChunk], k: int) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in chunks:
        did = item.chunk.doc_id
        if did not in seen:
            seen.add(did)
            ordered.append(did)
            if len(ordered) >= k:
                break
    return ordered


def precision_at_k(chunks: list[RetrievedChunk], relevant_doc_ids: list[str], k: int) -> float:
    if k <= 0 or not chunks:
        return 0.0
    top_docs = _dedupe_doc_ids(chunks, k)
    if not top_docs:
        return 0.0
    rel = set(relevant_doc_ids)
    hits = sum(1 for d in top_docs if d in rel)
    return round(hits / len(top_docs), 4)


def recall_at_k(chunks: list[RetrievedChunk], relevant_doc_ids: list[str], k: int) -> float:
    rel = set(relevant_doc_ids)
    if not rel or k <= 0 or not chunks:
        return 0.0
    top_docs = _dedupe_doc_ids(chunks, k)
    hits = sum(1 for d in top_docs if d in rel)
    return round(hits / len(rel), 4)


def reciprocal_rank(chunks: list[RetrievedChunk], relevant_doc_ids: list[str], k: int) -> float:
    rel = set(relevant_doc_ids)
    if not rel or k <= 0 or not chunks:
        return 0.0
    top_docs = _dedupe_doc_ids(chunks, k)
    for idx, doc_id in enumerate(top_docs, start=1):
        if doc_id in rel:
            return round(1.0 / idx, 4)
    return 0.0


def _content_tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS}


def lexical_faithfulness_fallback(answer: str, context: str) -> tuple[float, list[str]]:
    """Deterministic fallback grounding score when LLM judge JSON is unavailable."""
    ans_lower = answer.strip().lower()
    if not ans_lower:
        return 0.0, ["empty_answer"]
    if "cannot verify this from the provided context" in ans_lower:
        return 1.0, []

    ctx_tokens = _content_tokens(context)
    sentences = [s.strip() for s in re.split(r"[.!?]+", answer) if len(s.strip()) > 3]
    if not sentences:
        sentences = [answer.strip()]

    unsupported: list[str] = []
    supported_count = 0
    for sent in sentences:
        s_tokens = _content_tokens(sent)
        if not s_tokens:
            supported_count += 1
            continue
        overlap = len(s_tokens & ctx_tokens) / len(s_tokens)
        if overlap >= 0.4:
            supported_count += 1
        else:
            unsupported.append(sent)

    score = round(supported_count / len(sentences), 4)
    return score, unsupported


def _extract_json_dict(raw_text: str) -> dict | None:
    match = _JSON_BLOCK_RE.search(raw_text)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


class RAGJudge:
    """Scores faithfulness (hallucination check) and answer relevance."""

    def __init__(
        self,
        llm_client: LLMClient,
        judge_model: str,
        prompts: PromptRegistry | None = None,
    ) -> None:
        self.llm = llm_client
        self.judge_model = judge_model
        self.prompts = prompts or PromptRegistry()

    def score_faithfulness(self, answer: str, context: str) -> tuple[float, list[str]]:
        if "cannot verify this from the provided context" in answer.lower():
            return 1.0, []
        if not answer.strip():
            return 0.0, ["empty_answer"]

        tpl = self.prompts.get("judge_faithfulness_v1")
        user_prompt = tpl.render_user(context=context, answer=answer)
        try:
            resp = self.llm.generate(
                model=self.judge_model,
                system_prompt=tpl.system_prompt,
                user_prompt=user_prompt,
                temperature=0.0,
                max_tokens=256,
            )
            parsed = _extract_json_dict(resp.text)
            if parsed is not None and "faithfulness_score" in parsed:
                score = float(parsed["faithfulness_score"])
                score = round(min(max(score, 0.0), 1.0), 4)
                raw_unsupported = parsed.get("unsupported_claims", [])
                unsupported = [str(x) for x in raw_unsupported] if isinstance(raw_unsupported, list) else []

                # Guard against small judge models copying unrelated context sentences
                # into unsupported_claims when the answer itself never mentioned them.
                ans_tokens = _content_tokens(answer)
                verified_unsupported = [
                    claim
                    for claim in unsupported
                    if (_content_tokens(claim) & ans_tokens)
                ]
                if unsupported and not verified_unsupported:
                    # Judge flagged claims absent from the answer; fall back to lexical check.
                    return lexical_faithfulness_fallback(answer, context)

                # Guard against short entity answers falsely scored 0 when present verbatim in context.
                if score == 0.0 and len(ans_tokens) <= 4 and ans_tokens and ans_tokens.issubset(_content_tokens(context)):
                    return 1.0, []

                return score, verified_unsupported
        except Exception:
            pass

        return lexical_faithfulness_fallback(answer, context)

    def score_relevance(self, query: str, answer: str) -> float:
        if not answer.strip():
            return 0.0
        tpl = self.prompts.get("judge_relevance_v1")
        user_prompt = tpl.render_user(query=query, answer=answer)
        try:
            resp = self.llm.generate(
                model=self.judge_model,
                system_prompt=tpl.system_prompt,
                user_prompt=user_prompt,
                temperature=0.0,
                max_tokens=160,
            )
            parsed = _extract_json_dict(resp.text)
            if parsed is not None and "answer_relevance_score" in parsed:
                score = float(parsed["answer_relevance_score"])
                return round(min(max(score, 0.0), 1.0), 4)
        except Exception:
            pass

        q_tokens = _content_tokens(query)
        a_tokens = _content_tokens(answer)
        if not q_tokens:
            return 1.0
        return round(min(1.0, len(q_tokens & a_tokens) / max(1, len(q_tokens) * 0.5)), 4)


@dataclass
class EvalExperimentConfig:
    config_name: str
    retrieval_mode: RetrievalMode = "hybrid_rerank"
    prompt_version: str | None = None
    k: int = 5
    force_tier: ModelTier | None = None
    use_cache: bool = True
    use_llm_judge: bool = True


class EvaluationHarness:
    """Runs golden-dataset evaluations and logs comparative results to TelemetryStore."""

    def __init__(
        self,
        settings: Settings,
        retriever: HybridRetriever,
        llm_client: LLMClient | None = None,
        prompts: PromptRegistry | None = None,
        telemetry: TelemetryStore | None = None,
    ) -> None:
        self.settings = settings
        self.retriever = retriever
        self.llm: LLMClient = llm_client or OllamaClient(settings.ollama)
        self.prompts = prompts or PromptRegistry()
        self.telemetry = telemetry or TelemetryStore(settings.storage.sqlite_path)
        self.judge = RAGJudge(
            llm_client=self.llm,
            judge_model=settings.ollama.judge_model,
            prompts=self.prompts,
        )

    def run_eval(
        self,
        cases: list[EvalCase],
        exp: EvalExperimentConfig,
        progress_callback: Callable[[int, int, EvalCaseResult], None] | None = None,
        persist: bool = True,
    ) -> tuple[EvalRunSummary, list[EvalCaseResult]]:
        if not cases:
            raise ValueError("Cannot run evaluation on an empty list of EvalCase.")

        prompt_version = exp.prompt_version or self.settings.router.default_prompt_version
        cache_cfg = self.settings.cache.model_copy(update={"enabled": exp.use_cache})
        pipeline = RAGPipeline(
            settings=self.settings,
            retriever=self.retriever,
            llm_client=self.llm,
            cache=SemanticCache(cache_cfg),
            router=QueryRouter(self.settings.router, self.settings.ollama),
            prompts=self.prompts,
            telemetry=self.telemetry,
        )

        results: list[EvalCaseResult] = []
        total = len(cases)
        for idx, case in enumerate(cases, start=1):
            trace = pipeline.answer_query(
                QueryRequest(
                    query=case.query,
                    top_k=exp.k,
                    prompt_version=prompt_version,
                    bypass_cache=not exp.use_cache,
                    force_tier=exp.force_tier,
                ),
                retrieval_mode=exp.retrieval_mode,
                log_telemetry=persist,
            )

            p_at_k = precision_at_k(trace.retrieved_chunks, case.relevant_doc_ids, exp.k)
            r_at_k = recall_at_k(trace.retrieved_chunks, case.relevant_doc_ids, exp.k)
            mrr = reciprocal_rank(trace.retrieved_chunks, case.relevant_doc_ids, exp.k)

            context_text = format_context(trace.retrieved_chunks)
            if exp.use_llm_judge:
                faith_score, unsupported = self.judge.score_faithfulness(trace.answer, context_text)
                rel_score = self.judge.score_relevance(case.query, trace.answer)
            else:
                faith_score, unsupported = lexical_faithfulness_fallback(trace.answer, context_text)
                q_toks = _content_tokens(case.query)
                a_toks = _content_tokens(trace.answer)
                rel_score = round(min(1.0, len(q_toks & a_toks) / max(1, len(q_toks) * 0.5)), 4)

            case_result = EvalCaseResult(
                case_id=case.case_id,
                precision_at_k=p_at_k,
                recall_at_k=r_at_k,
                mrr=mrr,
                faithfulness_score=faith_score,
                unsupported_claims=unsupported,
                answer_relevance_score=rel_score,
                trace=trace,
            )
            results.append(case_result)
            if progress_callback is not None:
                progress_callback(idx, total, case_result)

        latencies = [r.trace.latencies.total_ms for r in results]
        cache_hits = sum(1 for r in results if r.trace.cache_status.value == "hit")
        fast_count = sum(1 for r in results if r.trace.route_decision.tier == ModelTier.FAST)
        total_cost = sum(r.trace.cost_usd for r in results)
        total_baseline = sum(r.trace.baseline_strong_cost_usd for r in results)
        reduction_pct = (
            ((total_baseline - total_cost) / total_baseline) * 100.0
            if total_baseline > 0
            else 0.0
        )

        summary = EvalRunSummary(
            config_name=exp.config_name,
            prompt_version=prompt_version,
            k=exp.k,
            total_cases=total,
            avg_precision_at_k=round(sum(r.precision_at_k for r in results) / total, 4),
            avg_recall_at_k=round(sum(r.recall_at_k for r in results) / total, 4),
            avg_mrr=round(sum(r.mrr for r in results) / total, 4),
            avg_faithfulness=round(sum(r.faithfulness_score for r in results) / total, 4),
            avg_answer_relevance=round(sum(r.answer_relevance_score for r in results) / total, 4),
            cache_hit_rate=round(cache_hits / total, 4),
            fast_tier_rate=round(fast_count / total, 4),
            p50_latency_ms=round(compute_percentile(latencies, 50), 2),
            p95_latency_ms=round(compute_percentile(latencies, 95), 2),
            p99_latency_ms=round(compute_percentile(latencies, 99), 2),
            total_cost_usd=round(total_cost, 6),
            avg_cost_per_query_usd=round(total_cost / total, 8),
            total_baseline_cost_usd=round(total_baseline, 6),
            cost_reduction_pct_vs_baseline=round(reduction_pct, 2),
        )
        if persist:
            self.telemetry.log_eval_run(summary, results)
        return summary, results


def format_eval_markdown_report(summaries: list[EvalRunSummary]) -> str:
    """Render a Markdown A/B comparison table across evaluation runs."""
    lines = [
        "# Evaluation Harness Comparison Report",
        "",
        "| Config | Prompt | Cases | P@k | R@k | MRR | Faithfulness | Relevance | Fast% | Cache% | p50 (ms) | p95 (ms) | Total Cost ($) | Cost Saved % |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        lines.append(
            f"| {s.config_name} | {s.prompt_version} | {s.total_cases} | "
            f"{s.avg_precision_at_k:.3f} | {s.avg_recall_at_k:.3f} | {s.avg_mrr:.3f} | "
            f"{s.avg_faithfulness:.3f} | {s.avg_answer_relevance:.3f} | "
            f"{s.fast_tier_rate * 100:.1f}% | {s.cache_hit_rate * 100:.1f}% | "
            f"{s.p50_latency_ms:.1f} | {s.p95_latency_ms:.1f} | "
            f"{s.total_cost_usd:.6f} | {s.cost_reduction_pct_vs_baseline:.1f}% |"
        )
    lines.append("")
    return "\n".join(lines)


def write_eval_report(summaries: list[EvalRunSummary], path: str | Path) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(format_eval_markdown_report(summaries), encoding="utf-8")
    return out_path
