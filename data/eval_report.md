# Evaluation Harness Comparison Report

| Config | Prompt | Cases | P@k | R@k | MRR | Faithfulness | Relevance | Fast% | Cache% | p50 (ms) | p95 (ms) | Total Cost ($) | Cost Saved % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline_dense_strong | rag_qa_v1 | 200 | 0.413 | 0.825 | 0.828 | 0.734 | 0.858 | 0.0% | 0.0% | 552.1 | 972.0 | 0.152290 | 0.0% |
| hybrid_rerank_routed | rag_qa_v2_strict | 200 | 0.438 | 0.905 | 0.927 | 0.787 | 0.813 | 54.0% | 2.5% | 711.9 | 1488.3 | 0.081475 | 53.2% |
