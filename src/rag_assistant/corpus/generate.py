"""Assemble the corpus: documents, a manifest and the ground-truth facts.

Layout under the corpus directory::

    docs/<doc_type>/<doc_id>.<md|html|txt>   the documents themselves
    manifest.jsonl                           one line of metadata per document
    facts.jsonl                              checkable question/answer pairs

Only ``docs/`` is knowledge-base content. The manifest plays the role of a
content-management export, and the facts file exists for building evaluation
sets; neither is meant to be ingested.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from rag_assistant.corpus import account_docs, policy_docs, product_docs
from rag_assistant.corpus.model import Document
from rag_assistant.corpus.render import render

DEFAULT_SEED = 7
MANIFEST = "manifest.jsonl"
FACTS = "facts.jsonl"


@dataclass(frozen=True)
class CorpusFile:
    path: str  # relative to the corpus directory, with forward slashes
    content: bytes


def all_documents() -> list[Document]:
    documents = [*product_docs.build(), *account_docs.build(), *policy_docs.build()]
    duplicates = [k for k, n in Counter(d.doc_id for d in documents).items() if n > 1]
    if duplicates:
        raise ValueError(f"duplicate document ids: {sorted(duplicates)}")
    return sorted(documents, key=lambda d: (d.doc_type, d.doc_id))


def _jsonl(rows: list[dict[str, object]]) -> bytes:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")


def build_corpus(seed: int = DEFAULT_SEED) -> list[CorpusFile]:
    """Every file of the corpus, in memory. The same seed gives identical bytes."""
    files: list[CorpusFile] = []
    manifest: list[dict[str, object]] = []
    facts: list[dict[str, object]] = []
    for doc in all_documents():
        fmt, text = render(doc, seed)
        content = text.encode("utf-8")
        path = f"docs/{doc.doc_type}/{doc.doc_id}.{fmt}"
        files.append(CorpusFile(path, content))
        manifest.append(
            {
                "doc_id": doc.doc_id,
                "title": doc.title,
                "doc_type": doc.doc_type,
                "product": doc.product,
                "region": doc.region,
                "status": doc.status,
                "superseded_by": doc.superseded_by,
                "version": doc.version,
                "effective": doc.effective,
                "updated": doc.updated,
                "format": fmt,
                "path": path,
                "sha256": hashlib.sha256(content).hexdigest(),
            }
        )
        for n, fact in enumerate(doc.facts, 1):
            facts.append(
                {
                    "fact_id": f"{doc.doc_id}#{n}",
                    "doc_id": doc.doc_id,
                    "doc_type": doc.doc_type,
                    "product": doc.product,
                    "region": doc.region,
                    "status": doc.status,
                    "section": fact.section,
                    "question": fact.question,
                    "answer": fact.answer,
                }
            )
    files.append(CorpusFile(MANIFEST, _jsonl(manifest)))
    files.append(CorpusFile(FACTS, _jsonl(facts)))
    return files


def _existing(root: Path) -> set[str]:
    found = {p.relative_to(root).as_posix() for p in (root / "docs").rglob("*") if p.is_file()}
    found |= {name for name in (MANIFEST, FACTS) if (root / name).is_file()}
    return found


def diff_corpus(root: Path, files: list[CorpusFile]) -> list[str]:
    """Differences between the files on disk and ``files``; empty when they match."""
    expected = {f.path: f.content for f in files}
    on_disk = _existing(root) if root.is_dir() else set()
    problems = [f"missing: {path}" for path in sorted(expected.keys() - on_disk)]
    problems += [f"unexpected: {path}" for path in sorted(on_disk - expected.keys())]
    problems += [
        f"changed: {path}"
        for path in sorted(expected.keys() & on_disk)
        if (root / path).read_bytes() != expected[path]
    ]
    return problems


def write_corpus(root: Path, files: list[CorpusFile]) -> int:
    """Write ``files`` under ``root`` and remove generated files that no longer belong."""
    expected = {f.path for f in files}
    if root.is_dir():
        for stale in _existing(root) - expected:
            (root / stale).unlink()
    for file in files:
        target = root / file.path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(file.content)
    return len(files)
