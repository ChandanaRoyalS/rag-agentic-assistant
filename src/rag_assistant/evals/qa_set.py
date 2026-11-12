"""Builds the 150 question-answer pairs the RAGAS evaluation runs on.

Each pair is one fact from the corpus's own fact list (``facts.jsonl``): the
question, the short answer, and the document that states it. The reference
answer RAGAS compares against is the sentence of that document which states the
fact, taken from the document itself, so the reference is the corpus's wording
and not something written for the evaluation.

The set shares no fact with the 80 prompt-evaluation queries, and every question
has exactly one current document that answers it, so "was the right document
retrieved" has a definite answer.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, TypedDict

from rag_assistant.evals.checks import contains_value
from rag_assistant.evals.query_set import load_facts, load_queries
from rag_assistant.ingestion.pipeline import build_chunks

SEED = 11
SIZES = {
    "how-to": 32,
    "troubleshooting": 30,
    "faq": 30,
    "release-note": 26,
    "policy": 20,
    "reference": 12,
}
TOTAL = sum(SIZES.values())
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD = re.compile(r"[a-z0-9$€£%.,-]+")
_STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "before",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "in",
        "is",
        "it",
        "long",
        "many",
        "much",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "what",
        "when",
        "which",
        "who",
        "with",
        "you",
        "your",
    ]
)


class QAPair(TypedDict):
    id: str
    question: str
    reference: str  # the sentence of the source document that states the answer
    reference_value: str  # the short answer, as in the fact list
    fact_id: str
    doc_id: str
    doc_type: str
    product: str
    region: str
    section: str


def _words(text: str) -> set[str]:
    return {word.strip(".,") for word in _WORD.findall(text.lower())} - _STOP - {""}


def reference_sentence(document_text: str, question: str, value: str) -> str:
    """The sentence of ``document_text`` that states ``value``; "" if none does.

    When several sentences contain the value, the one sharing most words with the
    question is taken, and the earliest of those.
    """
    asked = _words(question)
    best, best_score = "", -1
    for raw in _SENTENCE_END.split(document_text):
        sentence = raw.strip().removeprefix("- ").strip()
        if not sentence or not contains_value(sentence, value):
            continue
        score = len(asked & _words(sentence))
        if score > best_score:
            best, best_score = sentence, score
    return best


def document_texts(corpus_dir: Path, root: Path) -> dict[str, str]:
    """The cleaned text of every document, as the ingestion pipeline produces it."""
    chunks = build_chunks(corpus_dir, root=root, chunk_size=4000, chunk_overlap=0).chunks
    parts: dict[str, list[str]] = defaultdict(list)
    for chunk in chunks:
        parts[chunk.doc_id].append(chunk.text)
    return {doc_id: "\n".join(texts) for doc_id, texts in parts.items()}


def build_qa_set(corpus_dir: Path, root: Path, prompt_queries: Path) -> list[QAPair]:
    """The 150 pairs, in a fixed order."""
    facts = load_facts(corpus_dir)
    current = [fact for fact in facts if fact["status"] == "current"]
    asked_by = Counter(fact["question"] for fact in current)
    in_prompt_set = {
        fact["source"]
        for test in (load_queries(prompt_queries) if prompt_queries.is_file() else [])
        for fact in test["vars"]["expected"].get("facts", [])
    }
    texts = document_texts(corpus_dir, root)

    candidates: dict[str, list[tuple[dict[str, Any], str]]] = defaultdict(list)
    for fact in sorted(current, key=lambda fact: fact["fact_id"]):
        if asked_by[fact["question"]] != 1 or fact["fact_id"] in in_prompt_set:
            continue
        sentence = reference_sentence(
            texts.get(fact["doc_id"], ""), fact["question"], fact["answer"]
        )
        if sentence:
            candidates[fact["doc_type"]].append((fact, sentence))

    rng = random.Random(SEED)
    pairs: list[QAPair] = []
    for doc_type, wanted in SIZES.items():
        pool = candidates[doc_type]
        if len(pool) < wanted:
            raise ValueError(
                f"The corpus yields {len(pool)} usable {doc_type} facts; {wanted} are needed."
            )
        for fact, sentence in sorted(rng.sample(pool, wanted), key=lambda item: item[0]["fact_id"]):
            pairs.append(
                QAPair(
                    id=f"qa-{len(pairs) + 1:03d}",
                    question=fact["question"],
                    reference=sentence,
                    reference_value=fact["answer"],
                    fact_id=fact["fact_id"],
                    doc_id=fact["doc_id"],
                    doc_type=fact["doc_type"],
                    product=fact["product"],
                    region=fact["region"],
                    section=fact["section"],
                )
            )
    return pairs


def render(pairs: list[QAPair]) -> str:
    """The set as the text of the JSON Lines file."""
    return "".join(json.dumps(pair, ensure_ascii=False) + "\n" for pair in pairs)


def load_qa_set(path: Path) -> list[QAPair]:
    pairs: list[QAPair] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            pairs.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}, line {number}: not valid JSON ({exc.msg}).") from exc
    return pairs
