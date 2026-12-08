"""Complexity-aware query router assigning queries to fast or strong LLM tiers."""

from __future__ import annotations

import re

from .config import OllamaConfig, RouterConfig
from .schemas import ModelTier, RetrievedChunk, RouteDecision

_COMPARISON_CUES = (
    "compare",
    "contrast",
    "difference between",
    "similarities",
    "in common",
    "both ",
    "neither ",
    "which of the two",
    "which one",
    " or ",
    "between ",
    "more than",
    "less than",
    "older",
    "younger",
    "earlier",
    "later",
    "longer",
    "shorter",
    "larger",
    "smaller",
    "higher",
    "lower",
    "same ",
)

_REASONING_CUES = (
    "why ",
    "how did ",
    "how does ",
    "explain ",
    "synthesize",
    "evaluate",
    "trade-off",
    "tradeoff",
    "relationship between",
    "tied to",
    "connection between",
    "associated with",
    "what else",
)

_MULTI_CLAUSE_CUES = (" and ", " while ", " whereas ", " whose ", " whom ", " although ")
_BRIDGE_CUES = (
    "sponsored by",
    "written by",
    "founded by",
    "directed by",
    "owned by",
    "based in",
    "known as",
    "starred in",
    "played by",
    "created by",
    "built by",
)
_ENTITY_SPAN_RE = re.compile(r"\b[A-Z][a-zA-Z0-9-]*(?:\s+[A-Z][a-zA-Z0-9-]*)*\b")


class QueryRouter:
    """Scores query & retrieval complexity to route between fast and strong models."""

    def __init__(
        self,
        router_config: RouterConfig | None = None,
        ollama_config: OllamaConfig | None = None,
    ) -> None:
        self.router_config = router_config or RouterConfig()
        self.ollama_config = ollama_config or OllamaConfig()

    def score_complexity(
        self,
        query: str,
        retrieved_chunks: list[RetrievedChunk],
    ) -> tuple[float, list[str]]:
        score = 0.0
        reasons: list[str] = []
        q_lower = f" {query.strip().lower()} "
        words = query.split()
        word_count = len(words)

        # 1. Query length & multi-clause structure.
        if word_count >= 18:
            score += 0.22
            reasons.append(f"long_query:{word_count}_words")
        elif word_count >= 13:
            score += 0.12
            reasons.append(f"medium_query:{word_count}_words")

        if any(cue in q_lower for cue in _MULTI_CLAUSE_CUES):
            score += 0.18
            reasons.append("multi_clause_structure")

        # Multi-sentence queries almost always express multi-hop dependencies.
        sentence_breaks = len([s for s in re.split(r"[.?!]+", query) if s.strip()])
        if sentence_breaks >= 2:
            score += 0.25
            reasons.append(f"multi_sentence:{sentence_breaks}")

        # 2. Multi-hop comparison or reasoning cues.
        if any(cue in q_lower for cue in _COMPARISON_CUES):
            score += 0.30
            reasons.append("comparison_cue")

        if any(cue in q_lower for cue in _REASONING_CUES):
            score += 0.20
            reasons.append("reasoning_cue")

        if any(cue in q_lower for cue in _BRIDGE_CUES) and word_count >= 10:
            score += 0.22
            reasons.append("bridge_hop_cue")

        # 3. Multiple named entities (skipping sentence-initial word).
        tail = " ".join(words[1:]) if len(words) > 1 else ""
        entity_spans = _ENTITY_SPAN_RE.findall(tail)
        if len(entity_spans) >= 2:
            score += 0.22
            reasons.append(f"multi_entity:{len(entity_spans)}")

        # 4. Retrieval evidence dispersion / ambiguity across top chunks.
        if len(retrieved_chunks) >= 2:
            distinct_docs = {c.chunk.doc_id for c in retrieved_chunks[:3]}
            top_score = retrieved_chunks[0].rerank_score
            second_score = retrieved_chunks[1].rerank_score
            if len(distinct_docs) >= 2 and top_score is not None and second_score is not None:
                if top_score < 0.25 or (top_score - second_score) < 0.08:
                    score += 0.16
                    reasons.append("multi_doc_evidence_dispersion")

        if not reasons:
            reasons.append("simple_factoid_query")

        return round(min(max(score, 0.0), 1.0), 4), reasons

    def route(
        self,
        query: str,
        retrieved_chunks: list[RetrievedChunk],
        force_tier: ModelTier | None = None,
    ) -> RouteDecision:
        if force_tier == ModelTier.FAST:
            return RouteDecision(
                tier=ModelTier.FAST,
                model_name=self.ollama_config.fast_model,
                complexity_score=0.0,
                reasons=["forced_fast_tier"],
            )
        if force_tier == ModelTier.STRONG:
            return RouteDecision(
                tier=ModelTier.STRONG,
                model_name=self.ollama_config.strong_model,
                complexity_score=1.0,
                reasons=["forced_strong_tier"],
            )

        if not self.router_config.enabled:
            return RouteDecision(
                tier=ModelTier.STRONG,
                model_name=self.ollama_config.strong_model,
                complexity_score=1.0,
                reasons=["router_disabled_strong_default"],
            )

        complexity, reasons = self.score_complexity(query, retrieved_chunks)
        if complexity >= self.router_config.complexity_threshold:
            return RouteDecision(
                tier=ModelTier.STRONG,
                model_name=self.ollama_config.strong_model,
                complexity_score=complexity,
                reasons=reasons,
            )

        return RouteDecision(
            tier=ModelTier.FAST,
            model_name=self.ollama_config.fast_model,
            complexity_score=complexity,
            reasons=reasons,
        )
