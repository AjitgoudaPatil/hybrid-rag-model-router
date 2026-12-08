# Self-Evaluating Hybrid RAG & Model Router Platform

A local-first document Q&A and research engine featuring **BM25 + dense vector hybrid search**, **Reciprocal Rank Fusion (RRF)**, **FlashRank cross-encoder reranking**, **embedding-based semantic caching**, **complexity-aware LLM routing**, and an **automated 200-query evaluation harness** with latency, token-cost, and faithfulness telemetry.

## Architecture

- **Hybrid Retrieval + Reranking** ([retrieval.py](src/rag_router/retrieval.py)):
  - Sparse lexical retrieval via `rank-bm25` (`BM25Okapi`)
  - Dense semantic retrieval via `SentenceTransformers` (`BAAI/bge-small-en-v1.5`, L2-normalized)
  - Reciprocal Rank Fusion (`rrf_k = 60`) + `FlashRank` cross-encoder reranking (`ms-marco-MiniLM-L-12-v2`)
- **Semantic Cache** ([cache.py](src/rag_router/cache.py)):
  - Reuses single-pass query embeddings (`cosine_similarity >= 0.92`, TTL, LRU eviction)
  - Isolated by `prompt_version` and `retrieval_mode` so A/B experiments never leak stale answers
- **Complexity-Aware Model Router** ([router.py](src/rag_router/router.py)):
  - Scores query linguistic/structural complexity (multi-hop cues, comparisons, multi-clause/sentence structure, entity density) + retrieval evidence dispersion
  - Routes simple queries to the fast local model (`qwen2.5:0.5b`) and complex multi-hop queries to the stronger model (`qwen2.5:1.5b`)
- **Automated Evaluation Harness** ([evaluation.py](src/rag_router/evaluation.py)):
  - Balanced 200-query golden dataset (**100 simple SQuAD** + **100 complex HotpotQA**) built via [ingestion.py](src/rag_router/ingestion.py)
  - Measures document-deduplicated `Precision@k`, `Recall@k`, `MRR`, LLM-as-judge **Faithfulness / Hallucination** & **Answer Relevance**, `p50/p95/p99` latency, cache hit rate, tier split, and shadow API-equivalent cost reduction per prompt version
- **Observability, API & Dashboard** ([telemetry.py](src/rag_router/telemetry.py), [api.py](src/rag_router/api.py), [index.html](src/rag_router/static/index.html)):
  - SQLite WAL telemetry store (`query_traces`, `eval_runs`, `eval_case_results`)
  - FastAPI service + dark-mode Dashboard UI at `http://127.0.0.1:8000`

## Quickstart

```bash
# 1. Activate environment & verify tests
.venv/bin/pytest -v

# 2. Build 200-query golden benchmark & hybrid index
.venv/bin/python main.py build-benchmark --num-queries 200 --seed 42
.venv/bin/python main.py index

# 3. Pull local Ollama models (configured in config/settings.toml)
ollama pull qwen2.5:0.5b
ollama pull qwen2.5:1.5b

# 4. Ask a single question end-to-end
.venv/bin/python main.py ask "Which city in DeSoto County, Mississippi is WAVN tied to?"

# 5. Run baseline vs. hybrid+router evaluation comparison
.venv/bin/python main.py compare

# 6. Launch FastAPI + Evaluation Dashboard UI
.venv/bin/python main.py serve --host 127.0.0.1 --port 8000
```

## Requirements

- [Ollama](https://ollama.com) must be running (`ollama serve` or the desktop app) before `ask`, `compare` or `serve`.
- The FlashRank reranker model downloads automatically to `data/models/` on the first query, so the first `ask` needs an internet connection.

## Testing

The test suite has 15 tests covering the foundation, retrieval, pipeline, evaluation and API layers:

    .venv/bin/pytest -v

## Sample Results

200-query golden set (100 SQuAD + 100 HotpotQA), run locally with Ollama (`qwen2.5:0.5b` fast tier, `qwen2.5:1.5b` strong tier) via `main.py compare`. Full report: [`data/eval_report.md`](data/eval_report.md).

| Metric | Baseline (dense, strong-only, prompt v1) | Hybrid + rerank + routing (prompt v2_strict) |
|---|---|---|
| Precision@k | 0.413 | 0.438 |
| Recall@k | 0.825 | 0.905 |
| MRR | 0.828 | 0.927 |
| Faithfulness | 0.734 | 0.787 |
| Answer relevance | 0.858 | 0.813 |
| Fast-tier share | 0% | 54.0% |
| Cache hit rate | 0% | 2.5% |
| p50 / p95 latency | 552 / 972 ms | 712 / 1488 ms |
| Total cost (shadow API-equivalent) | $0.1523 | $0.0815 |
| Cost saved (harness-reported) | 0% | 53.2% |

Hybrid retrieval with reranking improves recall, MRR and faithfulness while routing roughly half the queries to the fast model cuts cost. The trade-off is higher latency from reranking and a small drop in answer relevance. The two configs also use different prompt versions, and faithfulness/relevance are scored by an LLM judge running on small local models.
