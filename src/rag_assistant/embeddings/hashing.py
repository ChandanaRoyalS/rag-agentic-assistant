"""A deterministic embedder that needs no network, model download or key.

Each text becomes a bag of words and word pairs, hashed into a fixed number of
buckets (the "hashing trick"), then scaled to unit length. Two texts that share
vocabulary get a high cosine similarity; texts that only share meaning do not.
That is enough to demo and test the whole pipeline offline, and it is not a
measure of how a real embedding model retrieves.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Sequence
from itertools import pairwise

from rag_assistant.embeddings.base import EmbeddingUsage

_WORD = re.compile(r"[^\W_]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "its",
        "my",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "so",
        "than",
        "that",
        "the",
        "their",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    }
)
_PAIR_WEIGHT = 0.5  # a matching word pair adds less than a matching word


def terms(text: str) -> list[str]:
    """The words of a text that carry meaning: lower-cased, common words dropped, plurals folded."""
    words: list[str] = []
    for word in _WORD.findall(text.lower()):
        if word in _STOPWORDS:
            continue
        # Fold simple plurals so "refunds" meets "refund".
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        words.append(word)
    return words


def _bucket(feature: str, dimension: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "big")
    return (value >> 1) % dimension, 1.0 if value & 1 else -1.0


class HashingEmbedder:
    """Offline stand-in for an embedding model. Same text, same vector, on any machine."""

    def __init__(self, dimension: int = 512) -> None:
        if dimension < 8:
            raise ValueError("dimension must be at least 8")
        self.name = "hashing-v1"
        self.dimension = dimension
        self.usage = EmbeddingUsage()

    def _embed(self, text: str) -> list[float]:
        words = terms(text)
        features: Counter[str] = Counter(words)
        pairs = Counter(f"{a} {b}" for a, b in pairwise(words))
        vector = [0.0] * self.dimension
        for feature, count in features.items():
            index, sign = _bucket(feature, self.dimension)
            vector[index] += sign * math.sqrt(count)
        for feature, count in pairs.items():
            index, sign = _bucket(feature, self.dimension)
            vector[index] += sign * math.sqrt(count) * _PAIR_WEIGHT
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector] if norm else vector

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        self.usage.texts += len(texts)  # requests stays 0: nothing leaves the machine
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    def request_count(self, texts: Sequence[str]) -> int:
        return 0
