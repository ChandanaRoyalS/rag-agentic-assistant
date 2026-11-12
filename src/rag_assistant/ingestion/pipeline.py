"""Discover documents, parse and chunk them, and write the results.

Two kinds of source folder are understood:

* A folder with a ``manifest.jsonl`` (the sample corpus). The manifest supplies
  each document's ID, title and metadata, the way a content-management export would.
* Any other folder (for example ``data/private/``). Every supported file under it
  is ingested; the ID comes from the file path and the title from the file itself.
"""

from __future__ import annotations

import json
import re
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from rag_assistant.ingestion.chunking import TOKENIZER, chunk_document
from rag_assistant.ingestion.cleaning import BoilerplateFilter
from rag_assistant.ingestion.loaders import SUPPORTED, parse
from rag_assistant.ingestion.models import Chunk, Skipped, SourceDocument

MANIFEST = "manifest.jsonl"
CHUNKS_FILE = "chunks.jsonl"
REPORT_FILE = "chunk_report.json"
_SIZE_BUCKETS: tuple[tuple[str, int], ...] = (
    ("1-25", 25),
    ("26-50", 50),
    ("51-100", 100),
    ("101-200", 200),
    ("201-400", 400),
    ("401-800", 800),
)


class ManifestError(ValueError):
    """The folder's ``manifest.jsonl`` cannot be used as written."""


@dataclass(frozen=True)
class IngestResult:
    chunks: list[Chunk]
    report: dict[str, object]


def _relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _slug(relative_path: Path) -> str:
    stem = relative_path.with_suffix("").as_posix().lower()
    return re.sub(r"[^a-z0-9]+", "-", stem).strip("-") or "document"


def discover(source_dir: Path, root: Path) -> tuple[list[SourceDocument], list[Skipped]]:
    """List the documents under ``source_dir`` and anything that will not be ingested."""
    documents: list[SourceDocument] = []
    skipped: list[Skipped] = []
    manifest = source_dir / MANIFEST

    if manifest.is_file():
        seen: set[str] = set()
        for number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            where = f"{_relative(manifest, root)}, line {number}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ManifestError(f"{where}: not valid JSON") from exc
            if not isinstance(row, dict) or not all(
                isinstance(row.get(key), str) and row[key] for key in ("doc_id", "path")
            ):
                raise ManifestError(f'{where}: needs "doc_id" and "path" as text')
            if row["doc_id"] in seen:
                raise ManifestError(f'{where}: doc_id "{row["doc_id"]}" is listed twice')
            seen.add(row["doc_id"])
            path = source_dir / row["path"]
            source = _relative(path, root)
            if not path.is_file():
                skipped.append(Skipped(source, "listed in the manifest but the file is missing"))
                continue
            fmt = SUPPORTED.get(path.suffix.lower())
            if fmt is None:
                skipped.append(Skipped(source, f"unsupported file type {path.suffix or '(none)'}"))
                continue
            documents.append(
                SourceDocument(
                    doc_id=row["doc_id"],
                    path=path,
                    source=source,
                    fmt=fmt,
                    title=row.get("title"),
                    doc_type=row.get("doc_type", "document"),
                    product=row.get("product", ""),
                    region=row.get("region", "global"),
                    status=row.get("status", "current"),
                    version=row.get("version", ""),
                    effective=row.get("effective", ""),
                    updated=row.get("updated", ""),
                )
            )
        return documents, skipped

    used_ids: Counter[str] = Counter()
    for path in sorted(p for p in source_dir.rglob("*") if p.is_file()):
        relative = path.relative_to(source_dir)
        if any(part.startswith(".") for part in relative.parts):
            continue  # hidden files and folders
        source = _relative(path, root)
        fmt = SUPPORTED.get(path.suffix.lower())
        if fmt is None:
            skipped.append(Skipped(source, f"unsupported file type {path.suffix or '(none)'}"))
            continue
        doc_id = _slug(relative)
        used_ids[doc_id] += 1
        if used_ids[doc_id] > 1:  # e.g. notes.md and notes.txt
            doc_id = f"{doc_id}-{fmt}"
        documents.append(
            SourceDocument(doc_id=doc_id, path=path, source=source, fmt=fmt, title=None)
        )
    return documents, skipped


def _token_summary(counts: list[int]) -> dict[str, object]:
    if not counts:
        return {"total": 0}
    ordered = sorted(counts)
    histogram: dict[str, int] = {label: 0 for label, _ in _SIZE_BUCKETS}
    histogram["over 800"] = 0
    for value in ordered:
        label = next((name for name, top in _SIZE_BUCKETS if value <= top), "over 800")
        histogram[label] += 1
    return {
        "total": sum(ordered),
        "min": ordered[0],
        "median": int(statistics.median(ordered)),
        "mean": round(statistics.fmean(ordered), 1),
        "p95": ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))],
        "max": ordered[-1],
        "histogram": histogram,
    }


def build_chunks(
    source_dir: Path,
    *,
    root: Path,
    chunk_size: int,
    chunk_overlap: int,
    boilerplate_patterns: tuple[str, ...] = (),
) -> IngestResult:
    """Parse and chunk every document under ``source_dir``. Reads files; writes nothing."""
    documents, skipped = discover(source_dir, root)
    boilerplate = BoilerplateFilter(boilerplate_patterns)
    chunks: list[Chunk] = []
    ingested: list[SourceDocument] = []
    sections_split = 0
    sections = 0

    for document in documents:
        try:
            text = document.path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            skipped.append(Skipped(document.source, "not valid UTF-8 text"))
            continue
        parsed = parse(
            text, document.fmt, fallback_title=document.path.stem, boilerplate=boilerplate
        )
        document_chunks = chunk_document(
            parsed, document, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        if not document_chunks:
            skipped.append(Skipped(document.source, "no content left after cleaning"))
            continue
        ingested.append(document)
        sections += len(parsed.sections)
        chunks.extend(document_chunks)
        sections_split += sum(1 for c in document_chunks if c.part == 1 and c.parts > 1)

    report: dict[str, object] = {
        "source": _relative(source_dir, root),
        "settings": {
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "tokenizer": TOKENIZER,
        },
        "documents": len(ingested),
        "documents_by_type": dict(sorted(Counter(d.doc_type for d in ingested).items())),
        "documents_by_format": dict(sorted(Counter(d.fmt for d in ingested).items())),
        "chunks": len(chunks),
        "chunks_by_type": dict(sorted(Counter(c.doc_type for c in chunks).items())),
        "sections": sections,
        "chunks_holding_several_sections": sum(1 for c in chunks if len(c.sections) > 1),
        "sections_split_into_several_chunks": sections_split,
        "boilerplate_blocks_removed": boilerplate.removed,
        "tokens_per_chunk": _token_summary([c.token_count for c in chunks]),
        "skipped": [{"source": s.source, "reason": s.reason} for s in skipped],
    }
    return IngestResult(chunks, report)


def write_outputs(result: IngestResult, out_dir: Path) -> tuple[Path, Path]:
    """Write ``chunks.jsonl`` and ``chunk_report.json``. Same input, same bytes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks_path = out_dir / CHUNKS_FILE
    report_path = out_dir / REPORT_FILE
    chunks_path.write_text(
        "".join(json.dumps(c.to_json(), ensure_ascii=False) + "\n" for c in result.chunks),
        encoding="utf-8",
    )
    report_path.write_text(
        json.dumps(result.report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return chunks_path, report_path
