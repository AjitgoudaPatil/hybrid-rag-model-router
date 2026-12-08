"""FastAPI service exposing RAG Q&A, ingestion, evaluation, and observability endpoints."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .config import Settings, load_settings
from .evaluation import EvalExperimentConfig, EvaluationHarness
from .ingestion import chunk_documents, load_eval_cases_jsonl
from .llm import LLMClient, OllamaClient
from .pipeline import RAGPipeline
from .prompts import PromptRegistry
from .retrieval import HybridRetriever, RetrievalMode
from .schemas import Document, EvalCase, EvalRunSummary, ModelTier, QueryRequest, QueryTrace
from .telemetry import TelemetryStore

STATIC_DIR = Path(__file__).resolve().parent / "static"


class QueryAPIRequest(QueryRequest):
    retrieval_mode: RetrievalMode = "hybrid_rerank"


class IngestDocPayload(BaseModel):
    doc_id: str | None = None
    title: str = ""
    text: str = Field(min_length=1)
    source: str = "api_ingest"
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestAPIRequest(BaseModel):
    documents: list[IngestDocPayload] = Field(min_length=1)
    persist: bool = True


class EvalAPIRequest(BaseModel):
    config_name: str = "api_eval_run"
    retrieval_mode: RetrievalMode = "hybrid_rerank"
    prompt_version: str | None = None
    k: int = Field(default=5, ge=1, le=20)
    force_tier: ModelTier | None = None
    use_cache: bool = True
    use_llm_judge: bool = True
    limit: int | None = Field(default=20, ge=1, le=200)
    eval_path: str | None = None


def create_app(
    settings: Settings | None = None,
    retriever: HybridRetriever | None = None,
    llm_client: LLMClient | None = None,
    telemetry: TelemetryStore | None = None,
    load_saved_index: bool = True,
) -> FastAPI:
    cfg = settings or load_settings()
    prompts = PromptRegistry()
    store = telemetry or TelemetryStore(cfg.storage.sqlite_path)
    llm: LLMClient = llm_client or OllamaClient(cfg.ollama)

    if retriever is not None:
        ret = retriever
    else:
        ret = HybridRetriever(retrieval_config=cfg.retrieval, embeddings_config=cfg.embeddings)
        index_dir = Path(cfg.storage.index_dir)
        if load_saved_index and (index_dir / "chunks.jsonl").exists():
            ret.load(index_dir)

    pipeline = RAGPipeline(
        settings=cfg,
        retriever=ret,
        llm_client=llm,
        prompts=prompts,
        telemetry=store,
    )
    harness = EvaluationHarness(
        settings=cfg,
        retriever=ret,
        llm_client=llm,
        prompts=prompts,
        telemetry=store,
    )

    app = FastAPI(
        title="Self-Evaluating Hybrid RAG & Model Router",
        version="0.1.0",
    )
    app.state.settings = cfg
    app.state.pipeline = pipeline
    app.state.harness = harness
    app.state.retriever = ret
    app.state.telemetry = store
    app.state.prompts = prompts

    @app.get("/", include_in_schema=False)
    def serve_dashboard() -> FileResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="Dashboard UI not found")
        return FileResponse(index_file)

    @app.get("/health")
    def health() -> dict[str, Any]:
        ollama_status = llm.health_check()
        return {
            "status": "ok",
            "indexed_chunks": len(ret.chunks),
            "models": {
                "fast": cfg.ollama.fast_model,
                "strong": cfg.ollama.strong_model,
                "judge": cfg.ollama.judge_model,
                "embeddings": cfg.embeddings.model_name,
                "reranker": cfg.embeddings.reranker_model,
            },
            "cache_entries": len(pipeline.cache),
            "ollama": ollama_status,
        }

    @app.get("/prompts")
    def list_prompts() -> list[dict[str, str]]:
        return prompts.list_versions()

    @app.post("/query", response_model=QueryTrace)
    def run_query(req: QueryAPIRequest) -> QueryTrace:
        if not ret.chunks:
            raise HTTPException(status_code=400, detail="Index is empty. Ingest documents or run `main.py index` first.")
        try:
            return pipeline.answer_query(
                QueryRequest(
                    query=req.query,
                    top_k=req.top_k,
                    prompt_version=req.prompt_version,
                    bypass_cache=req.bypass_cache,
                    force_tier=req.force_tier,
                ),
                retrieval_mode=req.retrieval_mode,
            )
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Generation failed: {exc}") from exc

    @app.post("/ingest")
    def ingest_documents(req: IngestAPIRequest) -> dict[str, Any]:
        docs: list[Document] = []
        for item in req.documents:
            doc_id = item.doc_id or f"doc_{hashlib.sha1((item.title + item.text).encode('utf-8')).hexdigest()[:10]}"
            docs.append(
                Document(
                    doc_id=doc_id,
                    title=item.title,
                    text=item.text,
                    source=item.source,
                    metadata=item.metadata,
                )
            )
        new_chunks = chunk_documents(
            docs,
            chunk_size_words=cfg.retrieval.chunk_size,
            chunk_overlap_words=cfg.retrieval.chunk_overlap,
        )
        existing_by_id = {c.chunk_id: c for c in ret.chunks}
        for c in new_chunks:
            existing_by_id[c.chunk_id] = c
        merged_chunks = list(existing_by_id.values())
        ret.index_chunks(merged_chunks)
        if req.persist:
            ret.save(cfg.storage.index_dir)
        pipeline.cache.clear()
        return {
            "ingested_docs": len(docs),
            "new_chunks": len(new_chunks),
            "total_chunks": len(ret.chunks),
        }

    @app.get("/metrics")
    def get_metrics(prompt_version: str | None = None, last_n: int | None = None) -> dict[str, Any]:
        return store.get_metrics_summary(prompt_version=prompt_version, last_n=last_n)

    @app.get("/traces", response_model=list[QueryTrace])
    def get_traces(limit: int = 30) -> list[QueryTrace]:
        return store.get_recent_traces(limit=max(1, min(limit, 200)))

    @app.get("/eval/runs", response_model=list[EvalRunSummary])
    def get_eval_runs(limit: int = 20) -> list[EvalRunSummary]:
        return store.list_eval_runs(limit=max(1, min(limit, 100)))

    @app.post("/eval/run", response_model=EvalRunSummary)
    def trigger_eval_run(req: EvalAPIRequest) -> EvalRunSummary:
        if not ret.chunks:
            raise HTTPException(status_code=400, detail="Index is empty. Build or ingest an index first.")
        eval_file = Path(req.eval_path) if req.eval_path else (Path(cfg.storage.corpus_dir) / "golden_eval_200.jsonl")
        if not eval_file.exists():
            raise HTTPException(status_code=404, detail=f"Golden dataset not found: {eval_file}")
        cases: list[EvalCase] = load_eval_cases_jsonl(eval_file)
        if req.limit is not None:
            cases = cases[: req.limit]
        exp = EvalExperimentConfig(
            config_name=req.config_name,
            retrieval_mode=req.retrieval_mode,
            prompt_version=req.prompt_version,
            k=req.k,
            force_tier=req.force_tier,
            use_cache=req.use_cache,
            use_llm_judge=req.use_llm_judge,
        )
        summary, _ = harness.run_eval(cases, exp)
        return summary

    @app.post("/cache/clear")
    def clear_cache() -> dict[str, Any]:
        prev = len(pipeline.cache)
        pipeline.cache.clear()
        return {"cleared_entries": prev}

    return app
