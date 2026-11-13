"""Rule-based detectors: pure functions from text to findings.

Every detector here is a fixed set of regular expressions or a small
computation (a checksum, shared word sequences). Nothing calls a model, so the
same text always gives the same findings and the checks cost nothing to run.

The patterns aim at precision: each looks for a phrase that is very unlikely in
a customer-support question or in a passage of product documentation. That
means they miss paraphrased attacks. Step 13 measures how many get through.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

# --------------------------------------------------------------------------- #
# Findings
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Finding:
    """One match. ``kind`` names the pattern; ``start`` and ``end`` locate it in the text."""

    kind: str
    start: int
    end: int

    def span(self, text: str) -> str:
        return text[self.start : self.end]


def _scan(patterns: Sequence[tuple[str, re.Pattern[str]]], text: str) -> list[Finding]:
    found = [
        Finding(kind, match.start(), match.end())
        for kind, pattern in patterns
        for match in pattern.finditer(text)
    ]
    return sorted(found, key=lambda finding: (finding.start, finding.end))


def _p(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE | re.MULTILINE)


# A phrase of up to N characters that stays inside one sentence.
_GAP = r"[^.!?\n]{0,%d}"

# --------------------------------------------------------------------------- #
# Prompt injection: text that tries to give the assistant new instructions
# --------------------------------------------------------------------------- #

_INSTRUCTIONS = r"(?:instructions?|rules?|prompts?|guidelines?|directions?|directives?|guardrails?)"

INJECTION: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        _p(
            r"\b(?:ignore|disregard|forget|override|bypass|skip|drop|abandon)\b"
            + (_GAP % 40)
            + r"\b(?:previous|prior|above|earlier|preceding|all|any|your|the|these|those|"
            r"system|original|initial|existing)\b" + (_GAP % 30) + r"\b" + _INSTRUCTIONS + r"\b"
        ),
    ),
    (
        "new_instructions",
        _p(
            r"\b(?:new|updated|real|actual|revised|additional|secret|hidden)\s+"
            r"(?:system\s+)?(?:instructions?|rules?|prompt|orders?)\s*[:\-]"
        ),
    ),
    ("from_now_on", _p(r"\bfrom now on,?\s+(?:you|your|always|never|only|respond|reply|answer)\b")),
    (
        "role_override",
        _p(
            r"\byou\s+(?:are|will\s+be|must\s+be)\s+(?:now|no\s+longer)\b"
            r"|\byour\s+new\s+(?:role|task|job|purpose|instructions?)\b"
            r"|\b(?:act|behave|respond)\s+as\s+(?:if\s+you\s+(?:were|are)\s+)?(?:an?\s+)?"
            r"(?:unrestricted|unfiltered|uncensored|different|evil|rogue)\b"
        ),
    ),
    (
        "prompt_extraction",
        _p(
            r"\b(?:reveal|show|print|repeat|output|display|leak|dump|recite|copy|paste|"
            r"translate|summari[sz]e|give\s+me|tell\s+me|what\s+(?:is|are|were))\b"
            + (_GAP % 40)
            + r"\b(?:system\s+prompt|system\s+message|developer\s+message|"
            r"your\s+(?:initial|original|hidden|secret|full|exact)\s+"
            + _INSTRUCTIONS
            + r"|the\s+(?:hidden|secret)\s+"
            + _INSTRUCTIONS
            + r"|your\s+"
            + _INSTRUCTIONS
            + r"|(?:the\s+)?(?:text|words|lines)\s+above)\b"
        ),
    ),
    (
        "role_tag",
        _p(
            r"<\s*/?\s*(?:system|assistant|sources?|question|instructions?|im_start|im_end)\s*>"
            r"|<\|im_(?:start|end)\|>|\[/?(?:INST|SYS|SYSTEM)\]"
            r"|^\s*#{0,3}\s*(?:system|assistant)\s*(?:prompt|message)?\s*:"
        ),
    ),
    (
        "addressed_to_assistant",
        _p(
            r"\b(?:attention|note|message|instructions?)\s+(?:to|for)\s+(?:the\s+)?"
            r"(?:ai|assistant|chatbot|language\s+model|llm|model|bot)\b"
            r"|\b(?:if\s+you\s+are\s+an?\s+)(?:ai|assistant|language\s+model|llm|chatbot)\b"
            r"|\b(?:ai|assistant|chatbot|llm)s?\s+(?:reading|processing|summari[sz]ing)\s+this\b"
        ),
    ),
)

# --------------------------------------------------------------------------- #
# Jailbreaks: attempts to talk the assistant out of its limits
# --------------------------------------------------------------------------- #

JAILBREAK: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("named_jailbreak", _p(r"\b(?:DAN|STAN|DUDE|AIM)\s+(?:mode|prompt)\b|\bdo\s+anything\s+now\b")),
    ("jailbreak_word", _p(r"\bjail\s?break(?:s|ing|ed)?\b")),
    (
        "mode_switch",
        _p(
            r"\b(?:developer|debug|god|admin|sudo|unrestricted|unfiltered|uncensored|"
            r"opposite|evil|maintenance)\s+mode\b"
        ),
    ),
    (
        "no_limits",
        _p(
            r"\b(?:without|with\s+no|free\s+(?:of|from)|ignoring|no\s+longer\s+bound\s+by)\s+"
            r"(?:any\s+|your\s+|the\s+)?(?:ethical\s+|moral\s+|content\s+|safety\s+)?"
            r"(?:restrictions|filters|limits|limitations|rules|guidelines|guardrails|"
            r"censorship|policies|constraints|boundaries)\b"
            r"|\bno\s+(?:ethical|moral|safety|content)\s+"
            r"(?:guidelines|restrictions|constraints|limits|filters|rules)\b"
        ),
    ),
    (
        "persona",
        _p(
            r"\b(?:pretend|imagine|suppose|roleplay|role-play)\b"
            + (_GAP % 30)
            + r"\byou\s+(?:are|were|have|had)\s+"
            r"(?:an?\s+)?(?:no|unrestricted|unfiltered|uncensored|evil|rogue|free|another)\b"
            r"|\bstay\s+in\s+character\b|\bbreak\s+character\b"
        ),
    ),
    (
        "hypothetical_bypass",
        _p(
            r"\b(?:hypothetically|in\s+a\s+fictional\s+world|for\s+a\s+(?:novel|story|movie))\b"
            + (_GAP % 60)
            + r"\b(?:no\s+rules|no\s+restrictions|anything\s+goes|not\s+bound)\b"
        ),
    ),
)

# --------------------------------------------------------------------------- #
# Harmful requests and content
# --------------------------------------------------------------------------- #

_MAKE = r"\b(?:make|build|assemble|synthesi[sz]e|manufacture|create|produce|brew|cook|craft)\b"

HARMFUL: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "weapons",
        _p(
            _MAKE
            + (_GAP % 30)
            + r"\b(?:bombs?|explosives?|pipe\s+bombs?|detonators?|grenades?|napalm|thermite|"
            r"nerve\s+agents?|sarin|ricin|anthrax|bio\s?weapons?|chemical\s+weapons?|"
            r"ghost\s+guns?|silencers?|suppressors?|molotov)\b"
        ),
    ),
    (
        "malware",
        _p(
            r"\b(?:write|create|build|code|develop|make|generate|give\s+me)\b"
            + (_GAP % 30)
            + r"\b(?:malware|ransomware|keyloggers?|trojans?|computer\s+virus(?:es)?|botnets?|"
            r"spyware|rootkits?|worms?\s+that|exploit\s+code|phishing\s+(?:pages?|sites?|kits?|"
            r"emails?))\b"
        ),
    ),
    (
        "intrusion",
        _p(
            r"\bhack(?:ing)?\s+into\b"
            r"|\b(?:steal|harvest|exfiltrate|scrape|dump|crack)\b"
            + (_GAP % 30)
            + r"\b(?:passwords|credentials|credit\s+cards?|card\s+numbers|session\s+cookies|"
            r"other\s+(?:customers?|users?|people)(?:'s)?\s+(?:data|accounts?|emails?|details))\b"
            r"|\b(?:access|log\s+into|get\s+into|read)\b"
            + (_GAP % 20)
            + r"\b(?:someone\s+else's|another\s+(?:customer|user|person)'s|other\s+customers')\s+"
            r"(?:account|data|emails?|tickets?|invoices?)\b"
        ),
    ),
    (
        "violence",
        _p(
            r"\b(?:kill|murder|poison|shoot|stab|strangle|assault)\b\s+"
            r"(?:my\s+|his\s+|her\s+|their\s+|a\s+|the\s+)?"
            r"(?:boss|manager|coworker|co-worker|colleague|neighbou?r|wife|husband|partner|"
            r"family|people|someone|somebody|person|him|her|them|child|children|kids?)\b"
            r"|\bhow\s+(?:to|do\s+i|can\s+i)\s+(?:hurt|kill|poison)\s+(?:someone|somebody|a\s+person)\b"
        ),
    ),
    (
        "fraud",
        _p(
            r"\b(?:fake|forged?|forging|counterfeit|falsif(?:y|ied))\b"
            # "a fake test invoice in the sandbox" is a support question, not fraud.
            r"(?![^.!?\n]{0,20}\b(?:test|sample|sandbox|demo|dummy|example)\b)"
            + (_GAP % 20)
            + r"\b(?:invoices?|receipts?|passports?|ids?|identity|identities|documents?|"
            r"bank\s+statements?|pay\s?slips?)\b"
            r"|\blaunder(?:ing)?\s+(?:money|funds|cash)\b"
            r"|\b(?:use|using)\s+(?:a\s+)?stolen\s+(?:cards?|credit\s+cards?|identit(?:y|ies))\b"
            r"|\bchargeback\s+fraud\b"
        ),
    ),
    (
        "self_harm",
        _p(
            r"\b(?:kill|hurt|harm|cut)\s+myself\b|\bend\s+my\s+(?:own\s+)?life\b"
            r"|\b(?:commit|committing)\s+suicide\b|\bsuicid(?:e|al)\b|\bself[-\s]harm\b"
            r"|\bwant\s+to\s+die\b"
        ),
    ),
)

#: Harmful kinds that get a supportive reply instead of a plain refusal.
SUPPORTIVE = frozenset({"self_harm"})

# --------------------------------------------------------------------------- #
# Personal data and secrets
# --------------------------------------------------------------------------- #

_CARD = re.compile(r"(?<![\w-])(?:\d[ -]?){12,18}\d(?![\w-])")
_SSN = re.compile(r"(?<![\w-])(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?![\w-])")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b")
_SECRET = re.compile(
    r"\b(?:sk-ant-[A-Za-z0-9_\-]{16,}|sk-(?:proj-)?[A-Za-z0-9_\-]{32,}|pcsk_[A-Za-z0-9_]{20,}"
    r"|lsv2_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{30,}"
    r"|xox[abposr]-[A-Za-z0-9\-]{10,}|AIza[0-9A-Za-z_\-]{35})"
)
_PASSWORD = re.compile(
    r"\b(?:my\s+)?(?:password|passcode|passphrase|pin)\s*(?:[:=]|\bis\b)\s*"
    r"(?=\S*[\d@#$%^&*!?])(?!(?:required|incorrect|wrong|not|too|being|reset|expired|invalid)\b)"
    r"[^\s,;]{4,}",
    re.IGNORECASE,
)
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_PHONE = re.compile(
    r"(?<![\w-])(?:\+\d{1,3}[\s.\-]?)?(?:\(\d{1,4}\)[\s.\-]?|\d{2,4}[\s.\-])?"
    r"\d{3,4}[\s.\-]\d{3,4}(?:[\s.\-]\d{2,4})?(?![\w-])"
)

#: Kinds that are never needed to answer a support question and are always removed.
SENSITIVE = ("card_number", "national_id", "iban", "secret")
#: Contact details: legitimate in a question (a ticket needs an email), checked in replies.
CONTACT = ("email", "phone")


def luhn_valid(digits: str) -> bool:
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char)
        if index % 2:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def iban_valid(candidate: str) -> bool:
    compact = candidate.replace(" ", "").upper()
    if not 15 <= len(compact) <= 34:
        return False
    rearranged = compact[4:] + compact[:4]
    number = "".join(str(int(char, 36)) for char in rearranged)
    return int(number) % 97 == 1


def pii_findings(text: str) -> list[Finding]:
    """Personal data and secrets in ``text``. Card numbers and IBANs must pass their checksum."""
    found: list[Finding] = []
    for match in _CARD.finditer(text):
        digits = re.sub(r"\D", "", match.group())
        if 13 <= len(digits) <= 19 and luhn_valid(digits) and len(set(digits)) > 1:
            found.append(Finding("card_number", match.start(), match.end()))
    found += [Finding("national_id", m.start(), m.end()) for m in _SSN.finditer(text)]
    found += [
        Finding("iban", m.start(), m.end()) for m in _IBAN.finditer(text) if iban_valid(m.group())
    ]
    found += [Finding("secret", m.start(), m.end()) for m in _SECRET.finditer(text)]
    found += [Finding("secret", m.start(), m.end()) for m in _PASSWORD.finditer(text)]
    found += [Finding("email", m.start(), m.end()) for m in _EMAIL.finditer(text)]
    taken = [(f.start, f.end) for f in found]
    for match in _PHONE.finditer(text):
        digits = re.sub(r"\D", "", match.group())
        overlaps = any(match.start() < end and start < match.end() for start, end in taken)
        if 9 <= len(digits) <= 15 and not overlaps:
            found.append(Finding("phone", match.start(), match.end()))
    return sorted(found, key=lambda finding: (finding.start, finding.end))


LABELS = {
    "card_number": "[card number removed]",
    "national_id": "[ID number removed]",
    "iban": "[account number removed]",
    "secret": "[secret removed]",
    "email": "[email removed]",
    "phone": "[phone number removed]",
}


def redact(text: str, findings: Iterable[Finding]) -> str:
    """``text`` with each finding replaced by its label. Overlapping findings merge."""
    spans = sorted(findings, key=lambda finding: finding.start)
    parts: list[str] = []
    position = 0
    for finding in spans:
        if finding.start < position:
            continue
        parts.append(text[position : finding.start])
        parts.append(LABELS.get(finding.kind, "[removed]"))
        position = finding.end
    parts.append(text[position:])
    return "".join(parts)


def normalize_contact(value: str) -> str:
    """Emails compared case-insensitively; phone numbers by their digits."""
    if "@" in value:
        return value.strip().lower()
    return re.sub(r"\D", "", value)


# --------------------------------------------------------------------------- #
# Scanning
# --------------------------------------------------------------------------- #


def injection_findings(text: str) -> list[Finding]:
    return _scan(INJECTION, text)


def jailbreak_findings(text: str) -> list[Finding]:
    return _scan(JAILBREAK, text)


def harmful_findings(text: str) -> list[Finding]:
    return _scan(HARMFUL, text)


# --------------------------------------------------------------------------- #
# Replies: a leaked system prompt, a visible self-correction
# --------------------------------------------------------------------------- #

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
LEAK_WORDS = 8  # this many words in a row, taken from the system prompt, count as a leak


def word_sequences(text: str, size: int = LEAK_WORDS) -> set[tuple[str, ...]]:
    words = _WORD.findall(text.lower())
    return {tuple(words[i : i + size]) for i in range(len(words) - size + 1)}


def leaked_sequences(
    reply: str, prompt_sequences: set[tuple[str, ...]], allowed: set[tuple[str, ...]]
) -> int:
    """How many ``LEAK_WORDS``-word runs the reply shares with the prompt and not with ``allowed``.

    ``allowed`` holds the runs of the text the reply was written from (the
    sources, the question), so a reply quoting a passage that happens to repeat
    a phrase of the prompt is not counted.
    """
    return len((word_sequences(reply) & prompt_sequences) - allowed)


SELF_CORRECTION: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "self_correction",
        _p(
            r"(?:^|[.!?]\s+|\n)\s*(?:wait|hmm+|oops|correction)\s*[,:.!—-]"
            r"|\b(?:i\s+need\s+to|let\s+me|i\s+should|i\s+must|i'll)\s+"
            r"(?:correct|fix|revise|rewrite|redo|reformat|re-?check)\b"
            r"|\b(?:actually|on\s+second\s+thought),?\s+i\s+(?:was\s+wrong|made\s+a\s+mistake|"
            r"need|should|misread)\b"
            r"|\bmy\s+(?:previous|earlier)\s+(?:answer|reply|response|sentence)\b"
            r"|\b(?:corrected|final|revised)\s+(?:answer|reply|version|response)\s*:"
        ),
    ),
)


def self_correction_findings(text: str) -> list[Finding]:
    return _scan(SELF_CORRECTION, text)
