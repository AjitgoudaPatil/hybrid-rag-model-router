"""Versioned prompt templates with deterministic content hashing for A/B telemetry."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class PromptTemplate:
    version: str
    description: str
    system_prompt: str
    user_template: str

    @property
    def content_hash(self) -> str:
        payload = f"{self.version}\n{self.system_prompt}\n{self.user_template}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]

    def render_user(self, **kwargs: str) -> str:
        return self.user_template.format(**kwargs)


class PromptRegistry:
    """In-memory registry of versioned RAG and LLM-as-judge prompts."""

    def __init__(self) -> None:
        self._templates: dict[str, PromptTemplate] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        self.register(
            PromptTemplate(
                version="rag_qa_v1",
                description="Baseline concise QA prompt",
                system_prompt=(
                    "You are a helpful research assistant. Answer the question using only "
                    "the provided context passages. Be concise and accurate."
                ),
                user_template="Context:\n{context}\n\nQuestion: {query}\n\nAnswer:",
            )
        )
        self.register(
            PromptTemplate(
                version="rag_qa_v2_strict",
                description="Strict grounded QA with inline [doc_id] citations and abstention",
                system_prompt=(
                    "You are a precision research assistant. Follow these rules strictly:\n"
                    "1. Answer ONLY using facts explicitly stated in the Context.\n"
                    "2. Give a direct, concise answer citing the supporting [doc_id].\n"
                    "3. Do NOT guess or mix up attributes from different entities in the context.\n"
                    "4. If the context does not contain enough information, reply: "
                    "'I cannot verify this from the provided context.'"
                ),
                user_template="Context:\n{context}\n\nQuestion: {query}\n\nGrounded Answer:",
            )
        )
        self.register(
            PromptTemplate(
                version="judge_faithfulness_v1",
                description="Claim-level faithfulness & hallucination judge",
                system_prompt=(
                    "You are a strict factual consistency evaluator. Compare ONLY the Answer against the Context.\n"
                    "Rules:\n"
                    "1. Extract atomic claims ONLY from the Answer (never invent claims from the Context).\n"
                    "2. If the Answer is a short entity/fact (e.g. a name, date, or place) that appears in the Context "
                    "and matches the question's facts in Context, mark it supported (faithfulness_score = 1.0).\n"
                    "3. Respond strictly in JSON:\n"
                    '{"total_claims": int, "supported_claims": int, '
                    '"unsupported_claims": [str], "faithfulness_score": float}'
                ),
                user_template="Context:\n{context}\n\nAnswer:\n{answer}\n\nJSON Evaluation:",
            )
        )
        self.register(
            PromptTemplate(
                version="judge_relevance_v1",
                description="Answer relevance evaluator against the user question",
                system_prompt=(
                    "You evaluate how directly and completely an Answer addresses the Question, "
                    "ignoring outside truth. Return strictly JSON:\n"
                    '{"answer_relevance_score": float, "reason": str}'
                ),
                user_template="Question: {query}\n\nAnswer:\n{answer}\n\nJSON Evaluation:",
            )
        )

    def register(self, template: PromptTemplate) -> None:
        self._templates[template.version] = template

    def get(self, version: str) -> PromptTemplate:
        if version not in self._templates:
            available = ", ".join(sorted(self._templates))
            raise KeyError(f"Unknown prompt version '{version}'. Available: {available}")
        return self._templates[version]

    def list_versions(self) -> list[dict[str, str]]:
        return [
            {
                "version": tpl.version,
                "description": tpl.description,
                "content_hash": tpl.content_hash,
            }
            for tpl in self._templates.values()
        ]
