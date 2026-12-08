"""Document chunking, local corpus loading, and public QA benchmark builder."""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Iterable

from .schemas import Chunk, Document, EvalCase


def _stable_doc_id(title: str, text: str) -> str:
    digest = hashlib.sha1(f"{title}\n{text}".encode("utf-8")).hexdigest()[:12]
    slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:32]
    return f"{slug}_{digest}" if slug else f"doc_{digest}"


def chunk_document(
    doc: Document,
    chunk_size_words: int = 250,
    chunk_overlap_words: int = 40,
) -> list[Chunk]:
    """Split a document into overlapping word-window chunks."""
    if chunk_size_words <= 0:
        raise ValueError("chunk_size_words must be positive")
    if chunk_overlap_words < 0 or chunk_overlap_words >= chunk_size_words:
        raise ValueError("chunk_overlap_words must be >= 0 and < chunk_size_words")

    words = doc.text.split()
    if not words:
        return []

    step = chunk_size_words - chunk_overlap_words
    chunks: list[Chunk] = []
    idx = 0
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size_words]
        if not window:
            break
        chunk_text = " ".join(window)
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}__c{idx}",
                doc_id=doc.doc_id,
                chunk_index=idx,
                title=doc.title,
                text=chunk_text,
                metadata=dict(doc.metadata),
            )
        )
        idx += 1
        if start + chunk_size_words >= len(words):
            break
    return chunks


def chunk_documents(
    docs: Iterable[Document],
    chunk_size_words: int = 250,
    chunk_overlap_words: int = 40,
) -> list[Chunk]:
    all_chunks: list[Chunk] = []
    for doc in docs:
        all_chunks.extend(
            chunk_document(
                doc,
                chunk_size_words=chunk_size_words,
                chunk_overlap_words=chunk_overlap_words,
            )
        )
    return all_chunks


def load_text_directory(directory: str | Path) -> list[Document]:
    """Load .txt and .md files from a directory into Document objects."""
    root = Path(directory)
    if not root.exists():
        return []
    docs: list[Document] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".txt", ".md"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            continue
        title = path.stem.replace("_", " ").replace("-", " ").strip()
        docs.append(
            Document(
                doc_id=_stable_doc_id(title, text),
                title=title,
                text=text,
                source=str(path),
                metadata={"filename": path.name},
            )
        )
    return docs


def save_jsonl(items: Iterable[Document | EvalCase], path: str | Path) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(item.model_dump_json() + "\n")
    return out_path


def load_documents_jsonl(path: str | Path) -> list[Document]:
    in_path = Path(path)
    with in_path.open("r", encoding="utf-8") as f:
        return [Document.model_validate_json(line) for line in f if line.strip()]


def load_eval_cases_jsonl(path: str | Path) -> list[EvalCase]:
    in_path = Path(path)
    with in_path.open("r", encoding="utf-8") as f:
        return [EvalCase.model_validate_json(line) for line in f if line.strip()]


def build_hotpotqa_benchmark(
    num_queries: int = 200,
    seed: int = 42,
    output_dir: str | Path = "data/corpus",
) -> tuple[list[Document], list[EvalCase]]:
    """Build a balanced simple/complex RAG benchmark from SQuAD + HotpotQA.

    - Simple (~50%): single-paragraph factual questions from rajpurkar/squad (validation).
    - Complex (~50%): multi-hop questions with hard distractors from hotpotqa/hotpot_qa (validation).
    """
    from datasets import load_dataset  # Imported lazily so offline tests stay fast

    rng = random.Random(seed)
    simple_target = num_queries // 2
    complex_target = num_queries - simple_target

    # 1. Sample simple single-hop queries from SQuAD validation.
    squad_stream = load_dataset("rajpurkar/squad", split="validation", streaming=True)
    squad_pool = []
    for i, row in enumerate(squad_stream):
        squad_pool.append(row)
        if i + 1 >= max(simple_target * 6, 800):
            break
    rng.shuffle(squad_pool)

    # Deduplicate contexts somewhat while sampling simple_target unique questions.
    simple_rows = squad_pool[:simple_target]

    # 2. Sample complex multi-hop queries from HotpotQA distractor validation.
    hotpot_stream = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation", streaming=True)
    hotpot_pool = []
    for i, row in enumerate(hotpot_stream):
        hotpot_pool.append(row)
        if i + 1 >= max(complex_target * 6, 800):
            break
    rng.shuffle(hotpot_pool)
    complex_rows = hotpot_pool[:complex_target]

    docs_by_id: dict[str, Document] = {}
    cases: list[EvalCase] = []

    for row in simple_rows:
        title = str(row["title"]).replace("_", " ").strip()
        context = str(row["context"]).strip()
        answers = row.get("answers", {}).get("text", [])
        if not context or not answers:
            continue
        doc_id = _stable_doc_id(title, context)
        if doc_id not in docs_by_id:
            docs_by_id[doc_id] = Document(
                doc_id=doc_id,
                title=title,
                text=f"{title}. {context}",
                source="squad:validation",
                metadata={"title": title},
            )
        cases.append(
            EvalCase(
                case_id=f"squad_{row['id']}",
                query=str(row["question"]).strip(),
                ground_truth_answer=str(answers[0]).strip(),
                relevant_doc_ids=[doc_id],
                difficulty="simple",
            )
        )

    for row in complex_rows:
        titles: list[str] = row["context"]["title"]
        sentences_list: list[list[str]] = row["context"]["sentences"]
        title_to_doc_id: dict[str, str] = {}

        for title, sentences in zip(titles, sentences_list):
            body = " ".join(s.strip() for s in sentences if s.strip())
            if not body:
                continue
            doc_id = _stable_doc_id(title, body)
            title_to_doc_id[title] = doc_id
            if doc_id not in docs_by_id:
                docs_by_id[doc_id] = Document(
                    doc_id=doc_id,
                    title=title,
                    text=f"{title}. {body}",
                    source="hotpot_qa:validation",
                    metadata={"title": title},
                )

        supporting_titles = set(row["supporting_facts"]["title"])
        relevant_doc_ids = sorted(
            {title_to_doc_id[t] for t in supporting_titles if t in title_to_doc_id}
        )
        if not relevant_doc_ids:
            continue

        cases.append(
            EvalCase(
                case_id=f"hotpot_{row['id']}",
                query=str(row["question"]).strip(),
                ground_truth_answer=str(row["answer"]).strip(),
                relevant_doc_ids=relevant_doc_ids,
                difficulty="complex",
            )
        )

    rng.shuffle(cases)
    docs = list(docs_by_id.values())
    out_dir = Path(output_dir)
    save_jsonl(docs, out_dir / "benchmark_docs.jsonl")
    save_jsonl(cases, out_dir / f"golden_eval_{len(cases)}.jsonl")
    return docs, cases
