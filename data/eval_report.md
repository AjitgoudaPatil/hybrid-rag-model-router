# Evaluation Harness Comparison Report

| Config | Prompt | Cases | P@k | R@k | MRR | Faithfulness | Relevance | Fast% | Cache% | p50 (ms) | p95 (ms) | Total Cost ($) | Cost Saved % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline_dense_strong | rag_qa_v1 | 200 | 0.413 | 0.825 | 0.828 | 0.751 | 0.851 | 0.0% | 0.0% | 563.9 | 1041.9 | 0.151830 | 0.0% |
| hybrid_rerank_routed | rag_qa_v2_strict | 200 | 0.438 | 0.905 | 0.927 | 0.780 | 0.805 | 54.0% | 2.5% | 745.0 | 1368.9 | 0.081230 | 53.3% |
