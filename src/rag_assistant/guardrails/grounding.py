"""Does each sentence of a reply stay inside the passages it cites?

A full answer to that needs a judge, as RAGAS uses. This check asks a narrower
question that a rule can answer: every number in a sentence, and every name
written with a capital letter (a plan, a region, a product, a role, a menu
path), must appear in a passage the sentence cites. A sentence without a
citation is checked against every passage the reply was written from.

It is built for the kind of slip Step 11 found: a correct answer followed by a
sentence that adds a plan, a region or a figure the passages do not state. It
cannot see a sentence that reuses the passages' own words to say something
they do not say.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

_MARKER = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
# The same split as the citation check's (rag.citations), kept here because the rag
# package imports this one; a test holds the two together.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def split_sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_END.split(text.strip()) if s.strip()]


_NUMBER = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)*")
# A run of capitalised words, joined by spaces, hyphens or "&": "United Kingdom", "Asia-Pacific".
_NAME = re.compile(r"\b[A-Z][A-Za-z0-9]*(?:[\-&][A-Z][A-Za-z0-9]*)*(?:\s+[A-Z][A-Za-z0-9]*)*")
_WORD = re.compile(r"[a-z0-9]+")
# A sentence that talks about the sources instead of the subject: rule 7 of the prompts.
_ABOUT_SOURCES = re.compile(
    r"\b(?:source|passage|document)s?\s+(?:\[?\d+\]?|one|two|three|four|five)\b"
    r"|\bthe\s+(?:sources?|passages?|documents?)\s+(?:you\s+gave|provided|given|say|says|"
    r"state|states|show|shows|mention|mentions|do\s+not|don't|does\s+not|doesn't)\b"
    r"|\bciting\s+\[\d",
    re.IGNORECASE,
)
# A sentence that only says what is not known makes no claim to check.
_NO_CLAIM = re.compile(
    r"\b(?:i\s+)?(?:don't|do\s+not|doesn't|does\s+not|can't|cannot|couldn't|could\s+not)\s+"
    r"(?:have|find|see|say|mention|cover|contain|include|state)\b",
    re.IGNORECASE,
)

#: Capitalised words that are not names: sentence openers and words a reply uses
#: about itself or the conversation.
NOT_NAMES = frozenset(
    """
    a an the this that these those it its if in on at for to of and or but so as by with
    you your yours we our us i my me he she they them their there here then than when
    where what which who whom whose why how yes no not all any each every both either
    neither some most more many much few one also only just however instead otherwise
    note please see read go open select choose click enter type use set check ask
    after before during until while since because although though unless once
    from into onto over under between about above below up down out off
    is are was were be been being has have had do does did can could will would
    shall should may might must per via within without
    source sources passage passages document documents section sections page pages
    plan plans region regions price prices version versions step steps
    customers customer users user faq faqs
    monday tuesday wednesday thursday friday saturday sunday
    january february march april may june july august september october november december
    """.split()  # noqa: SIM905 - a word list is easier to read and edit this way
)

#: Names the documents' metadata stands for: a source tagged region="eu" supports
#: "European Union" even when its text does not say it. These are the region codes
#: of the sample corpus; documents of your own may need their own.
REGION_NAMES: Mapping[str, tuple[str, ...]] = {
    "us": ("united states", "us", "usa", "america"),
    "eu": ("european union", "eu", "europe"),
    "uk": ("united kingdom", "uk", "britain", "great britain"),
    "apac": ("asia pacific", "asia-pacific", "apac", "asia"),
    "global": ("global", "all regions", "every region", "worldwide"),
}

_NUMBER_WORDS = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five",
    "6": "six", "7": "seven", "8": "eight", "9": "nine", "10": "ten", "11": "eleven",
    "12": "twelve", "15": "fifteen", "20": "twenty", "24": "twenty-four", "30": "thirty",
    "60": "sixty", "90": "ninety", "100": "hundred",
}  # fmt: skip


@dataclass(frozen=True)
class Passage:
    """What a sentence may lean on: a passage's text and the metadata shown with it."""

    text: str
    title: str = ""
    section: str = ""
    region: str = ""
    status: str = ""

    def support(self) -> str:
        names = " ".join(REGION_NAMES.get(self.region.lower(), (self.region,)))
        return " ".join((self.title, self.section, self.text, names, self.status)).lower()


@dataclass(frozen=True)
class SentenceCheck:
    sentence: str
    cited: tuple[int, ...]
    missing: tuple[str, ...]  # numbers and names that no passage it leans on contains
    about_sources: bool = False  # it describes the sources rather than answering

    @property
    def grounded(self) -> bool:
        return not self.missing and not self.about_sources


def _normalize_number(value: str) -> str:
    return value.replace(",", "")


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def key_terms(sentence: str) -> tuple[set[str], set[str]]:
    """The numbers and the names in a sentence, citation markers left out."""
    plain = _MARKER.sub(" ", sentence)
    numbers = {_normalize_number(match) for match in _NUMBER.findall(plain)}
    names: set[str] = set()
    opening = re.match(r"\s*[\"'(]*", plain)
    first = opening.end() if opening else 0
    for match in _NAME.finditer(plain):
        words = match.group().split()
        if match.start() == first and len(words) == 1:
            continue  # a capital at the start of a sentence says nothing
        while words and words[0].lower() in NOT_NAMES:
            words = words[1:]  # "The Business" -> "Business"
        while words and words[-1].lower() in NOT_NAMES:
            words = words[:-1]  # "United Kingdom FAQ" -> "United Kingdom"
        name = " ".join(words)
        if name and name.lower() not in NOT_NAMES and not name.isdigit():
            names.add(name)
    return numbers, names


def _same_number(a: str, b: str) -> bool:
    if a == b:
        return True
    # "7" matches "07" in a date such as 2026-09-07.
    return a.isdigit() and b.isdigit() and int(a) == int(b)


def _contains_number(support: str, number: str) -> bool:
    for found in _NUMBER.findall(support):
        if _same_number(_normalize_number(found), number):
            return True
        if any(_same_number(part, number) for part in re.split(r"[.,]", found)):
            return True
    word = _NUMBER_WORDS.get(number)
    return word is not None and re.search(rf"\b{re.escape(word)}\b", support) is not None


def _singular(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


def _contains_name(support_words: set[str], support: str, name: str) -> bool:
    """True when the passages contain the name, plural or singular ("Admins", "Admin")."""
    words = [_singular(word) for word in _words(name)]
    if not words:
        return True
    if len(words) == 1:
        return words[0] in support_words
    phrase = " ".join(words)
    return f" {phrase} " in f" {' '.join(_singular(w) for w in _words(support))} "


def check_sentences(reply: str, passages: Mapping[int, Passage]) -> list[SentenceCheck]:
    """One check per sentence of ``reply``. ``passages`` maps citation numbers to passages."""
    every = " ".join(passage.support() for passage in passages.values())
    checks: list[SentenceCheck] = []
    for sentence in split_sentences(reply):
        cited = tuple(int(n) for group in _MARKER.findall(sentence) for n in group.split(","))
        leaned_on = [passages[n] for n in cited if n in passages]
        support = " ".join(p.support() for p in leaned_on) if leaned_on else every
        if _NO_CLAIM.search(sentence):
            checks.append(SentenceCheck(sentence, cited, ()))
            continue
        if _ABOUT_SOURCES.search(_MARKER.sub(" ", sentence)):
            checks.append(SentenceCheck(sentence, cited, (), about_sources=True))
            continue
        support_words = {_singular(word) for word in _words(support)}
        numbers, names = key_terms(sentence)
        missing = sorted(n for n in numbers if not _contains_number(support, n))
        missing += sorted(n for n in names if not _contains_name(support_words, support, n))
        checks.append(SentenceCheck(sentence, cited, tuple(missing)))
    return checks


def keep_grounded(reply: str, checks: Sequence[SentenceCheck]) -> str:
    """The reply with every ungrounded sentence left out."""
    return " ".join(check.sentence.strip() for check in checks if check.grounded).strip()
