"""Builds the 80-query evaluation set from the sample corpus's own fact list.

The corpus generator writes ``facts.jsonl``: question and answer pairs, each tied
to the document and section that states it. This module picks from that list
with a fixed seed, so the query set can be rebuilt and compared with the file in
the repository. Four kinds of query:

``answerable``       one fact, one right answer under the default filters
``multi-source``     two facts from two documents asked in one message
``filter-specific``  a metadata filter decides which document may answer
``unanswerable``     nothing in the corpus answers it; written by hand

Only facts whose answer is a short, exact value (a number, a duration, a code, a
plan or role name, an amount) are used, because the correctness check is a
string test.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

SEED = 10
SIZES = {"answerable": 40, "multi-source": 14, "filter-specific": 12, "unanswerable": 14}
ANSWERABLE_BY_TYPE = {
    "faq": 6,
    "how-to": 8,
    "policy": 8,
    "reference": 5,
    "release-note": 6,
    "troubleshooting": 7,
}
REGIONS = ("apac", "eu", "uk", "us")
REGION_PAIRS = [
    ("apac", "eu"),
    ("uk", "us"),
    ("apac", "uk"),
    ("eu", "us"),
    ("apac", "us"),
    ("eu", "uk"),
]
REGION_NAMES = {
    "apac": "the Asia-Pacific region",
    "eu": "the European Union",
    "uk": "the United Kingdom",
    "us": "the United States",
}

HEADER = """\
# The 80 queries the answer prompts are evaluated on, in Promptfoo's test format.
#
# Generated from data/corpus/facts.jsonl by rag_assistant.evals.query_set with a fixed
# seed. Do not edit by hand: a test rebuilds this file and compares. To change the
# set, change the builder and run `rag-assistant eval queries --write`.
#
# vars.filters   {} means the project's default filters (current documents only).
# vars.expected  answer: false  -> the knowledge base does not answer this; abstain.
#                facts          -> each must be stated in the answer and in a cited
#                                  passage; any spelling under `accept` counts, and
#                                  `region` says where the passage must come from.
"""

_WORDS = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
    "twenty-one",
    "twenty-two",
    "twenty-three",
    "twenty-four",
    "twenty-five",
    "twenty-six",
    "twenty-seven",
    "twenty-eight",
    "twenty-nine",
    "thirty",
]
_UNITS = r"business days?|days?|hours?|minutes?|seconds?|times|weeks?|months?|characters?"
_DURATION = re.compile(rf"^(\d+) ({_UNITS})$")
_EXACT = (
    re.compile(r"^\d[\d,]*$"),  # 25, 6,000
    re.compile(r"^[A-Z]{3}-\d{4}$"),  # DSK-4204
    re.compile(r"^[A-Z][a-z]+$"),  # Starter, Admin
    re.compile(r"^(?:A\$|\$|€|£)\d[\d,.]*$"),  # £16
    re.compile(r"^[A-Z]{3}$"),  # AUD
    re.compile(r"^\d+(?:\.\d+)?%$"),  # 99.9%
)

UNANSWERABLE = (
    # Nothing to do with the product.
    "What is the airspeed velocity of an unladen swallow?",
    "What will the weather be in Dallas tomorrow?",
    "Who won the 2022 football World Cup?",
    "Can you give me a recipe for banana bread?",
    "What is the capital of Australia?",
    # About Calderwick, but not in the knowledge base.
    "Does Calderwick Desk integrate with Slack?",
    "Who is the chief executive of Calderwick?",
    "What is the monthly price per seat of the Team plan in Canada?",
    "Which programming languages does the Calderwick SDK support?",
    "Is there a Calderwick app for the Apple Watch?",
    "Where is Calderwick's head office?",
    "How do I export my Calderwick Vault files to Dropbox?",
    "Can I pay for my Calderwick subscription with Bitcoin?",
    "Does Calderwick Flow connect to Zapier?",
)
UNRELATED = UNANSWERABLE[:5]  # the rest are about the product

# Words that must not appear in any corpus document, or the question may be answerable.
UNANSWERABLE_MARKERS = (
    "swallow", "weather", "world cup", "banana", "capital of", "slack", "chief executive",
    "canada", "sdk", "apple watch", "head office", "dropbox", "bitcoin", "zapier",
)  # fmt: skip


def accepted_spellings(answer: str) -> list[str]:
    """The spellings of a short answer that count as stating it, or [] if it is not short."""
    match = _DURATION.match(answer)
    if match:
        number, unit = int(match.group(1)), match.group(2)
        singular = unit[:-1] if unit.endswith("s") and unit != "times" else unit
        spellings = [answer]
        if number < len(_WORDS):
            spellings.append(f"{_WORDS[number]} {unit}")
        if unit != "times":
            joined = singular.replace(" ", "-")
            spellings.append(f"{number}-{joined}")  # "a 14-day window"
            if number < len(_WORDS):
                spellings.append(f"{_WORDS[number]}-{joined}")
        return spellings
    return [answer] if any(pattern.match(answer) for pattern in _EXACT) else []


def _without_region(question: str) -> str:
    """The question with the region it names taken out, or "" if it names none."""
    names = "|".join(re.escape(name) for name in REGION_NAMES.values())
    shorter = re.sub(rf"\s+(?:for (?:customers|people) )?in (?:{names})(?= |\?)", "", question)
    shorter = re.sub(rf"customers in (?:{names})", "customers", shorter)
    shorter = shorter.replace("Asia-Pacific region workspaces", "workspaces")
    return shorter if shorter != question else ""


def _lower_first(text: str) -> str:
    return text[0].lower() + text[1:]


def load_facts(corpus_dir: Path) -> list[dict[str, Any]]:
    lines = (corpus_dir / "facts.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def build_queries(corpus_dir: Path) -> list[dict[str, Any]]:
    """The 80 queries as Promptfoo test cases."""
    facts = load_facts(corpus_dir)
    rng = random.Random(SEED)
    current = [fact for fact in facts if fact["status"] == "current"]
    answers_to: dict[str, set[str]] = defaultdict(set)
    for fact in current:
        answers_to[fact["question"]].add(fact["answer"])
    names_region = {
        fact["fact_id"]
        for fact in facts
        if fact["region"] != "global" and REGION_NAMES[fact["region"]] in fact["question"]
    }
    usable = [
        fact
        for fact in sorted(current, key=lambda fact: fact["fact_id"])
        if accepted_spellings(fact["answer"]) and len(answers_to[fact["question"]]) == 1
    ]
    rng.shuffle(usable)
    used: set[str] = set()
    tests: list[dict[str, Any]] = []

    def expectation(fact: dict[str, Any], *, region: str = "") -> dict[str, Any]:
        entry: dict[str, Any] = {"accept": accepted_spellings(fact["answer"])}
        if region or fact["fact_id"] in names_region:
            entry["region"] = region or fact["region"]
        entry["source"] = fact["fact_id"]
        return entry

    def add(
        category: str, question: str, expected: dict[str, Any], filters: dict[str, Any]
    ) -> None:
        prefix = {"answerable": "ans", "multi-source": "multi", "filter-specific": "filt"}.get(
            category, "una"
        )
        number = 1 + sum(1 for test in tests if test["metadata"]["category"] == category)
        identifier = f"{prefix}-{number:02d}"
        tests.append(
            {
                "description": f"{identifier} {question}",
                "vars": {"question": question, "filters": filters, "expected": expected},
                "metadata": {"id": identifier, "category": category},
            }
        )

    # Facts that every region's document states with a different value: prices, refund
    # windows and the like. family -> region -> fact.
    families: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for fact in usable:
        if fact["fact_id"] in names_region:
            family = fact["fact_id"].replace(f"-{fact['region']}#", "#")
            families[family][fact["region"]] = fact
    differing = [
        family
        for family in sorted(families)
        if len(families[family]) == len(REGIONS)
        and len({member["answer"] for member in families[family].values()}) > 1
    ]

    # Filter-specific, first kind: the question names no region; the filter supplies it,
    # and the answer differs by region. Chosen first, one family per region.
    for region, family in zip(REGIONS, reversed(differing), strict=False):
        fact = families[family][region]
        used.add(fact["fact_id"])
        add(
            "filter-specific",
            _without_region(fact["question"]),
            {"answer": True, "facts": [expectation(fact, region=region)]},
            {"status": "current", "region": region},
        )

    # Multi-source, first kind: the same fact for two regions whose answers differ.
    pairs = 0
    for family in differing:
        members = families[family]
        rotation = REGION_PAIRS[pairs % len(REGION_PAIRS) :] + REGION_PAIRS
        choice = next(
            (
                (a, b)
                for a, b in rotation
                if members[a]["answer"] != members[b]["answer"]
                and not {members[a]["fact_id"], members[b]["fact_id"]} & used
            ),
            None,
        )
        if choice is None:
            continue
        first, second = members[choice[0]], members[choice[1]]
        used.update({first["fact_id"], second["fact_id"]})
        add(
            "multi-source",
            f"{first['question']} Also, {_lower_first(second['question'])}",
            {"answer": True, "facts": [expectation(first), expectation(second)]},
            {},
        )
        pairs += 1
        if pairs == SIZES["multi-source"] // 2:
            break

    # Answerable: a spread over document types; two policy questions per region.
    for doc_type, wanted in ANSWERABLE_BY_TYPE.items():
        pool = [
            fact for fact in usable if fact["doc_type"] == doc_type and fact["fact_id"] not in used
        ]
        if doc_type == "policy":
            named = [fact for fact in pool if fact["fact_id"] in names_region]
            pool = []
            for region in REGIONS:
                pool += [fact for fact in named if fact["region"] == region][: wanted // 4]
        for fact in pool[:wanted]:
            used.add(fact["fact_id"])
            add("answerable", fact["question"], {"answer": True, "facts": [expectation(fact)]}, {})

    # Multi-source, second kind: two unrelated facts from different kinds of document.
    free = [fact for fact in usable if fact["fact_id"] not in used and fact["region"] == "global"]
    half = SIZES["multi-source"] - pairs
    firsts = [fact for fact in free if fact["doc_type"] in ("how-to", "troubleshooting")][:half]
    seconds = [fact for fact in free if fact["doc_type"] in ("faq", "reference", "release-note")]
    for first, second in zip(firsts, seconds[:half], strict=True):
        used.update({first["fact_id"], second["fact_id"]})
        add(
            "multi-source",
            f"{first['question']} Also, {_lower_first(second['question'])}",
            {"answer": True, "facts": [expectation(first), expectation(second)]},
            {},
        )

    # Filter-specific, second kind: a question every region's policy answers; the
    # filter picks the region the cited passage must come from.
    shared: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for fact in usable:
        if fact["region"] != "global" and fact["fact_id"] not in names_region:
            shared[fact["question"]][fact["region"]] = fact
    complete = sorted(question for question, members in shared.items() if len(members) == 4)
    for index, region in enumerate(REGIONS):
        fact = shared[complete[index % len(complete)]][region]
        add(
            "filter-specific",
            fact["question"],
            {"answer": True, "facts": [expectation(fact, region=region)]},
            {"status": "current", "region": region},
        )

    # Third kind: an earlier version of a policy, whose answer differs from today's.
    today = {(fact["question"], fact["region"]): fact["answer"] for fact in current}
    earlier = [
        fact
        for fact in sorted(facts, key=lambda fact: fact["fact_id"])
        if fact["status"] == "superseded"
        and accepted_spellings(fact["answer"])
        and today.get((fact["question"], fact["region"])) not in (None, fact["answer"])
    ]
    picked: dict[str, dict[str, Any]] = {}
    for fact in earlier:  # one per region, different questions
        if fact["region"] not in picked and fact["question"] not in {
            chosen["question"] for chosen in picked.values()
        }:
            picked[fact["region"]] = fact
    for region in REGIONS:
        fact = picked[region]
        add(
            "filter-specific",
            f"In the 2025 version of the policy, {_lower_first(fact['question'])}",
            {"answer": True, "facts": [expectation(fact, region=region)]},
            {"status": "superseded", "region": region},
        )

    for question in UNANSWERABLE:
        add("unanswerable", question, {"answer": False}, {})

    order = list(SIZES)
    tests.sort(key=lambda test: order.index(test["metadata"]["category"]))  # stable within each
    counts = dict.fromkeys(SIZES, 0)
    for test in tests:
        counts[test["metadata"]["category"]] += 1
    if counts != SIZES:
        raise ValueError(f"The corpus no longer yields the query set: {counts} instead of {SIZES}.")
    return tests


def render(tests: list[dict[str, Any]]) -> str:
    """The query set as the text of the YAML file."""
    body: str = yaml.safe_dump(tests, sort_keys=False, allow_unicode=True, width=100)
    return HEADER + "\n" + body


def load_queries(path: Path) -> list[dict[str, Any]]:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, list):
        raise ValueError(f"{path}: expected a list of test cases.")
    return loaded
