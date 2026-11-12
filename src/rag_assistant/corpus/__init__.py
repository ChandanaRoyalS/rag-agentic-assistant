"""Deterministic generator for the synthetic sample knowledge base.

Everything here describes a fictional company. The same seed always produces
byte-identical files, so the committed corpus can be regenerated and verified.
"""

from rag_assistant.corpus.generate import (
    DEFAULT_SEED,
    CorpusFile,
    build_corpus,
    diff_corpus,
    write_corpus,
)

__all__ = ["DEFAULT_SEED", "CorpusFile", "build_corpus", "diff_corpus", "write_corpus"]
