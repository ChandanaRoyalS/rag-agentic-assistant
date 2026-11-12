"""Turn raw documents into clean, section-aware chunks.

Stages: discover sources, parse each format into sections of blocks, strip
boilerplate and normalize text, then pack whole sections into chunks, splitting
only a section that is too long on its own. Everything here is deterministic
and runs offline.
"""

from rag_assistant.ingestion.models import Chunk, ParsedDocument, Section
from rag_assistant.ingestion.pipeline import (
    IngestResult,
    ManifestError,
    build_chunks,
    write_outputs,
)

__all__ = [
    "Chunk",
    "IngestResult",
    "ManifestError",
    "ParsedDocument",
    "Section",
    "build_chunks",
    "write_outputs",
]
