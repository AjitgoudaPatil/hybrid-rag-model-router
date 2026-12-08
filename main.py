"""CLI entry point for the Self-Evaluating Hybrid RAG & Model Router Platform."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from rag_router.config import load_settings
from rag_router.evaluation import (
    EvalExperimentConfig,
    EvaluationHarness,
    write_eval_report,
)
from rag_router.ingestion import (
    build_hotpotqa_benchmark,
    chunk_documents,
    load_documents_jsonl,
    load_eval_cases_jsonl,
    load_text_directory,
)
from rag_router.llm import FakeLLMClient
from rag_router.pipeline import RAGPipeline
from rag_router.prompts import PromptRegistry
from rag_router.retrieval import HybridRetriever
from rag_router.schemas import ModelTier, QueryRequest
from rag_router.telemetry import TelemetryStore


def cmd_status() -> None:
    console = Console()
    settings = load_settings()
    prompts = PromptRegistry()
    store = TelemetryStore(settings.storage.sqlite_path)

    console.print("[bold cyan]Self-Evaluating RAG & Model Router Platform[/bold cyan]")
    console.print(
        f"Models: fast=[green]{settings.ollama.fast_model}[/green], "
        f"strong=[yellow]{settings.ollama.strong_model}[/yellow], "
        f"embeddings=[blue]{settings.embeddings.model_name}[/blue]"
    )

    table = Table(title="Registered Prompt Versions")
    table.add_column("Version", style="cyan")
    table.add_column("Hash", style="magenta")
    table.add_column("Description")
    for item in prompts.list_versions():
        table.add_row(item["version"], item["content_hash"], item["description"])
    console.print(table)

    summary = store.get_metrics_summary()
    console.print(f"Telemetry DB: {settings.storage.sqlite_path} | Queries logged: {summary['total_queries']}")


def cmd_build_benchmark(num_queries: int, seed: int) -> None:
    console = Console()
    settings = load_settings()
    console.print(f"Building {num_queries}-query HotpotQA benchmark into {settings.storage.corpus_dir}...")
    docs, cases = build_hotpotqa_benchmark(
        num_queries=num_queries,
        seed=seed,
        output_dir=settings.storage.corpus_dir,
    )
    console.print(f"[green]Saved {len(docs)} documents and {len(cases)} eval cases.[/green]")


def cmd_index(corpus_path: str | None) -> None:
    console = Console()
    settings = load_settings()
    corpus_dir = Path(settings.storage.corpus_dir)
    if corpus_path:
        docs = load_documents_jsonl(corpus_path)
    elif (corpus_dir / "benchmark_docs.jsonl").exists():
        docs = load_documents_jsonl(corpus_dir / "benchmark_docs.jsonl")
    else:
        docs = load_text_directory(corpus_dir)

    if not docs:
        console.print("[red]No documents found to index.[/red]")
        return

    chunks = chunk_documents(
        docs,
        chunk_size_words=settings.retrieval.chunk_size,
        chunk_overlap_words=settings.retrieval.chunk_overlap,
    )
    console.print(f"Chunked {len(docs)} docs -> {len(chunks)} chunks. Building hybrid index...")
    retriever = HybridRetriever(
        retrieval_config=settings.retrieval,
        embeddings_config=settings.embeddings,
    )
    retriever.index_chunks(chunks)
    out = retriever.save(settings.storage.index_dir)
    console.print(f"[green]Index saved to {out}[/green]")


def cmd_search(query: str, mode: str, top_k: int) -> None:
    console = Console()
    settings = load_settings()
    retriever = HybridRetriever(
        retrieval_config=settings.retrieval,
        embeddings_config=settings.embeddings,
    )
    retriever.load(settings.storage.index_dir)
    hits, ret_ms, rerank_ms = retriever.retrieve(query, mode=mode, top_k=top_k)  # type: ignore[arg-type]
    console.print(f"Mode={mode} | retrieval={ret_ms}ms | rerank={rerank_ms}ms")
    for rank, hit in enumerate(hits, start=1):
        console.print(
            f"[bold]{rank}. \\[{escape(hit.chunk.doc_id)}][/bold] "
            f"rerank={hit.rerank_score} rrf={hit.rrf_score} bm25={hit.bm25_score} dense={hit.dense_score}\n"
            f"   {escape(hit.chunk.text[:220])}..."
        )


def cmd_ask(query: str, mode: str, top_k: int, prompt_version: str | None, bypass_cache: bool) -> None:
    console = Console()
    settings = load_settings()
    retriever = HybridRetriever(
        retrieval_config=settings.retrieval,
        embeddings_config=settings.embeddings,
    )
    retriever.load(settings.storage.index_dir)
    pipeline = RAGPipeline(settings=settings, retriever=retriever)
    trace = pipeline.answer_query(
        QueryRequest(
            query=query,
            top_k=top_k,
            prompt_version=prompt_version,
            bypass_cache=bypass_cache,
        ),
        retrieval_mode=mode,  # type: ignore[arg-type]
    )
    console.print(f"[bold cyan]Answer:[/bold cyan] {escape(trace.answer)}")
    console.print(
        f"Tier=[yellow]{trace.route_decision.tier.value}[/yellow] ({trace.route_decision.model_name}) | "
        f"Cache={trace.cache_status.value} | Total={trace.latencies.total_ms}ms | "
        f"Tokens={trace.token_usage.total_tokens} | Cost=${trace.cost_usd:.6f}"
    )


def cmd_eval(
    eval_path: str | None,
    mode: str,
    prompt_version: str | None,
    top_k: int,
    limit: int | None,
    no_judge: bool,
    force_strong: bool,
    no_cache: bool,
    mock_llm: bool,
    config_name: str | None,
) -> None:
    console = Console()
    settings = load_settings()
    corpus_dir = Path(settings.storage.corpus_dir)
    target_eval = Path(eval_path) if eval_path else (corpus_dir / "golden_eval_200.jsonl")
    cases = load_eval_cases_jsonl(target_eval)
    if limit is not None:
        cases = cases[:limit]

    retriever = HybridRetriever(
        retrieval_config=settings.retrieval,
        embeddings_config=settings.embeddings,
    )
    retriever.load(settings.storage.index_dir)

    llm_client = FakeLLMClient() if mock_llm else None
    harness = EvaluationHarness(settings=settings, retriever=retriever, llm_client=llm_client)
    exp = EvalExperimentConfig(
        config_name=config_name or f"{mode}_{'strong' if force_strong else 'routed'}",
        retrieval_mode=mode,  # type: ignore[arg-type]
        prompt_version=prompt_version,
        k=top_k,
        force_tier=ModelTier.STRONG if force_strong else None,
        use_cache=not no_cache,
        use_llm_judge=not no_judge,
    )
    console.print(f"Running eval '[cyan]{exp.config_name}[/cyan]' on {len(cases)} cases...")

    def _on_progress(idx: int, total: int, res) -> None:
        if idx % 10 == 0 or idx == total:
            console.print(
                f"  [{idx}/{total}] tier={res.trace.route_decision.tier.value} "
                f"R@k={res.recall_at_k:.2f} faith={res.faithfulness_score:.2f} "
                f"total={res.trace.latencies.total_ms:.0f}ms"
            )

    summary, _ = harness.run_eval(cases, exp, progress_callback=_on_progress)

    table = Table(title=f"Eval Summary: {summary.config_name}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Precision@k / Recall@k / MRR", f"{summary.avg_precision_at_k:.3f} / {summary.avg_recall_at_k:.3f} / {summary.avg_mrr:.3f}")
    table.add_row("Faithfulness / Relevance", f"{summary.avg_faithfulness:.3f} / {summary.avg_answer_relevance:.3f}")
    table.add_row("Fast Tier % / Cache Hit %", f"{summary.fast_tier_rate * 100:.1f}% / {summary.cache_hit_rate * 100:.1f}%")
    table.add_row("Latency p50 / p95 / p99 (ms)", f"{summary.p50_latency_ms} / {summary.p95_latency_ms} / {summary.p99_latency_ms}")
    table.add_row("Total Cost vs Baseline ($)", f"${summary.total_cost_usd:.6f} vs ${summary.total_baseline_cost_usd:.6f}")
    table.add_row("Cost Reduction %", f"{summary.cost_reduction_pct_vs_baseline:.2f}%")
    console.print(table)


def cmd_compare(limit: int | None, no_judge: bool, mock_llm: bool, top_k: int) -> None:
    console = Console()
    settings = load_settings()
    target_eval = Path(settings.storage.corpus_dir) / "golden_eval_200.jsonl"
    cases = load_eval_cases_jsonl(target_eval)
    if limit is not None:
        cases = cases[:limit]

    retriever = HybridRetriever(
        retrieval_config=settings.retrieval,
        embeddings_config=settings.embeddings,
    )
    retriever.load(settings.storage.index_dir)

    llm_client = FakeLLMClient() if mock_llm else None
    harness = EvaluationHarness(settings=settings, retriever=retriever, llm_client=llm_client)

    configs = [
        EvalExperimentConfig(
            config_name="baseline_dense_strong",
            retrieval_mode="dense",
            prompt_version="rag_qa_v1",
            k=top_k,
            force_tier=ModelTier.STRONG,
            use_cache=False,
            use_llm_judge=not no_judge,
        ),
        EvalExperimentConfig(
            config_name="hybrid_rerank_routed",
            retrieval_mode="hybrid_rerank",
            prompt_version="rag_qa_v2_strict",
            k=top_k,
            force_tier=None,
            use_cache=True,
            use_llm_judge=not no_judge,
        ),
    ]
    summaries = []
    for cfg in configs:
        console.print(f"Running config '[cyan]{cfg.config_name}[/cyan]' ({len(cases)} cases)...")

        def _on_progress(idx: int, total: int, res, name: str = cfg.config_name) -> None:
            if idx % 10 == 0 or idx == total:
                console.print(
                    f"  [{name} {idx}/{total}] tier={res.trace.route_decision.tier.value} "
                    f"R@k={res.recall_at_k:.2f} faith={res.faithfulness_score:.2f} "
                    f"total={res.trace.latencies.total_ms:.0f}ms"
                )

        summary, _ = harness.run_eval(cases, cfg, progress_callback=_on_progress)
        summaries.append(summary)

    report_path = write_eval_report(summaries, "data/eval_report.md")
    console.print(f"[green]Comparison report written to {report_path}[/green]")


def cmd_serve(host: str, port: int) -> None:
    import uvicorn

    from rag_router.api import create_app

    app = create_app()
    uvicorn.run(app, host=host, port=port)


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG & Model Router Platform CLI")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("status", help="Show platform configuration and telemetry status")

    bench = sub.add_parser("build-benchmark", help="Download & save 200-query HotpotQA benchmark")
    bench.add_argument("--num-queries", type=int, default=200)
    bench.add_argument("--seed", type=int, default=42)

    idx = sub.add_parser("index", help="Chunk corpus and build hybrid BM25 + dense index")
    idx.add_argument("--corpus-path", type=str, default=None)

    srch = sub.add_parser("search", help="Run retrieval query against saved index")
    srch.add_argument("query", type=str)
    srch.add_argument("--mode", choices=["bm25", "dense", "hybrid", "hybrid_rerank"], default="hybrid_rerank")
    srch.add_argument("--top-k", type=int, default=3)

    ask = sub.add_parser("ask", help="Run end-to-end RAG + cache + router + Ollama generation")
    ask.add_argument("query", type=str)
    ask.add_argument("--mode", choices=["bm25", "dense", "hybrid", "hybrid_rerank"], default="hybrid_rerank")
    ask.add_argument("--top-k", type=int, default=3)
    ask.add_argument("--prompt-version", type=str, default=None)
    ask.add_argument("--bypass-cache", action="store_true")

    ev = sub.add_parser("eval", help="Run automated evaluation harness on golden dataset")
    ev.add_argument("--eval-path", type=str, default=None)
    ev.add_argument("--mode", choices=["bm25", "dense", "hybrid", "hybrid_rerank"], default="hybrid_rerank")
    ev.add_argument("--prompt-version", type=str, default=None)
    ev.add_argument("--top-k", type=int, default=3)
    ev.add_argument("--limit", type=int, default=None)
    ev.add_argument("--no-judge", action="store_true")
    ev.add_argument("--force-strong", action="store_true")
    ev.add_argument("--no-cache", action="store_true")
    ev.add_argument("--mock-llm", action="store_true")
    ev.add_argument("--config-name", type=str, default=None)

    cmp_p = sub.add_parser("compare", help="Compare baseline dense strong vs hybrid rerank + router")
    cmp_p.add_argument("--limit", type=int, default=None)
    cmp_p.add_argument("--top-k", type=int, default=3)
    cmp_p.add_argument("--no-judge", action="store_true")
    cmp_p.add_argument("--mock-llm", action="store_true")

    srv = sub.add_parser("serve", help="Start FastAPI service and Evaluation Dashboard UI")
    srv.add_argument("--host", type=str, default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()
    if args.command == "build-benchmark":
        cmd_build_benchmark(args.num_queries, args.seed)
    elif args.command == "index":
        cmd_index(args.corpus_path)
    elif args.command == "search":
        cmd_search(args.query, args.mode, args.top_k)
    elif args.command == "ask":
        cmd_ask(args.query, args.mode, args.top_k, args.prompt_version, args.bypass_cache)
    elif args.command == "eval":
        cmd_eval(
            args.eval_path,
            args.mode,
            args.prompt_version,
            args.top_k,
            args.limit,
            args.no_judge,
            args.force_strong,
            args.no_cache,
            args.mock_llm,
            args.config_name,
        )
    elif args.command == "compare":
        cmd_compare(args.limit, args.no_judge, args.mock_llm, args.top_k)
    elif args.command == "serve":
        cmd_serve(args.host, args.port)
    else:
        cmd_status()


if __name__ == "__main__":
    main()
