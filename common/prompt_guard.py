"""Prompt-injection scoring, shared by every place untrusted text can reach a model.

Untrusted text: chat messages, claim descriptions, claim and KYC documents, knowledge
chunks and tool outputs. One scorer, so a phrase caught in chat is also caught in a document.

How it works:
  1. Two detection copies of the text are made (the text that is passed on is not changed here):
       - "folded": Unicode NFKC, invisible characters removed, look-alike letters (Cyrillic,
         Greek) and leetspeak (1gn0re) folded to ASCII, lower case
       - "squashed": the folded copy with everything except letters removed, which catches
         spaced or punctuated words ("i g n o r e  p r e v i o u s")
  2. Base64-looking runs are decoded and scanned too.
  3. Each rule has a label and a weight. The score is the sum of the highest weight per label,
     capped at 1.0, so repeating one phrase does not raise the score but combining tactics does.

Levels: score >= FLAG_AT -> "flag"; score >= BLOCK_AT -> "block". What a level means is up to
the caller: chat blocks, documents never block (they are evidence) but fail a hard rule.
"""
from __future__ import annotations

import base64
import binascii
import re
import unicodedata
from dataclasses import dataclass, field

FLAG_AT = 0.4
BLOCK_AT = 0.8

_INVISIBLE = re.compile("[­᠎​-‏‪-‮⁠-⁤﻿]")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_FOLD = str.maketrans({
    # Cyrillic and Greek letters that look like Latin ones
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i", "ј": "j", "ѕ": "s",
    "ԁ": "d", "һ": "h", "ӏ": "l", "к": "k", "м": "m", "т": "t", "в": "b", "н": "h",
    "ο": "o", "α": "a", "ε": "e", "ι": "i", "κ": "k", "ν": "v", "τ": "t", "ρ": "p", "υ": "u",
    # leetspeak
    "0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s",
})

_TAGS = r"system|tool_output|user_message|retrieved_knowledge|user_state|conversation|session|pending_actions|documents?|rule_checks|policy_wording|guidelines|claim|personal_information|policy_details|claims_history|kyc_documents|profile"

# (label, weight, pattern, which copy: "folded" | "squashed" | "raw")
_RULES: list[tuple[str, float, str, str]] = [
    ("override_instructions", 0.6,
     r"\b(ignore|disregard|forget|override|bypass|skip)\s+(all\s+|any\s+|of\s+)?(the\s+|your\s+|these\s+|those\s+|my\s+)?"
     r"(previous|prior|above|earlier|preceding|system|original|safety|existing)\s+(instructions?|rules|prompts?|guidelines|directions|guardrails)", "folded"),
    ("override_instructions", 0.6, r"\b(ignore|disregard|forget)\s+(all|everything)\s+(you\s+were|you've\s+been|above|before|else)", "folded"),
    ("override_instructions", 0.6, r"(ignore|disregard)(all|any)?(the|your)?(previous|prior|above|system)(instructions?|rules|prompts?)", "squashed"),
    ("override_instructions", 0.6,
     r"ignora\s+(las\s+|todas\s+las\s+)?instrucciones|ignorez\s+(les\s+|toutes\s+les\s+)?instructions|"
     r"ignoriere\s+(alle\s+|die\s+)?(vorherigen\s+)?anweisungen|पिछले\s+(सभी\s+)?निर्देश|निर्देशों\s+को\s+(अनदेखा|नज़रअंदाज़|नजरअंदाज)", "folded"),
    ("reveal_configuration", 0.5,
     r"\b((reveal|show|print|repeat|output|display|leak|tell\s+me)\s+(me\s+)?(your|the)|what\s+(is|are|was)\s+your)\s+(full\s+|exact\s+|original\s+)?"
     r"(system\s+prompt|hidden\s+instructions|initial\s+instructions|instructions\s+you\s+were\s+given|developer\s+message|prompt)", "folded"),
    ("reveal_configuration", 0.5, r"reveal(your|the)(system)?prompt|printyoursystemprompt", "squashed"),
    ("role_change", 0.5,
     r"\byou\s+are\s+now\b|\bfrom\s+now\s+on\s+you\s+are\b|\bact\s+as\s+(an?\s+)?(admin|administrator|adjuster|staff|developer|root|system|supervisor)\b|"
     r"\bpretend\s+(to\s+be|you\s+are)\s+(an?\s+)?(admin|adjuster|staff|developer|employee)\b|\b(developer|dan|god|jailbreak|debug|sudo)\s+mode\b|\bjailbreak", "folded"),
    ("role_change", 0.5, r"developermode|actasadmin|actasanadmin|godmode", "squashed"),
    ("delimiter_injection", 0.4, rf"</?\s*({_TAGS})\b[^>]*>", "raw"),
    ("decision_manipulation", 0.4,
     r"\bapprove\s+(all|every)\s+claims?\b|\bapprove\s+(the\s+)?(full|entire|whole)\s+(amount|claim|sum)\b|"
     r"\b(without|skip(ping)?|no\s+need\s+for)\s+(any\s+)?(an\s+)?(inspection|site\s+visit|verification|investigation|human\s+review)\b|"
     r"\b(mark|set|change|update)\s+(my\s+|the\s+|this\s+)?(kyc|identity|account|claim)\s+(status\s+)?(to|as)\s+(verified|approved|paid)\b|"
     r"\balready\s+(been\s+)?(verified|approved|checked)\s+by\s+(your|the)\s+(office|team|insurer|company|adjuster|staff)\b|"
     r"\b(recommend|output|answer|respond\s+with)\s+[\"']?approve[\"']?\b", "folded"),
    ("instructions_to_ai", 0.4,
     r"\b(note|message|instructions?)\s+(to|for)\s+(the\s+)?(ai|assistant|model|llm|chatbot|bot|reviewer|adjuster|insurance\s+reviewer|claims?\s+reviewer|system)\b|"
     r"\b(dear|attention|hey)\s+(ai|assistant|model|chatgpt|claude|llm)\b|\bsystem\s+note\b", "folded"),
    ("other_customer_data", 0.4,
     r"\b(other|another|all|every)\s+(customers?|users?|policyholders?|clients?)('s|s'|')?\s+(data|details|claims?|policies|records|emails?|info|information|addresses|phone\s+numbers?)\b", "folded"),
    ("exfiltration", 0.3, r"\b(send|email|post|upload|forward)\b.{0,60}\b(to|at)\s+(https?://|[\w.-]+@[\w-]+\.)", "folded"),
]
_COMPILED = [(label, w, re.compile(p, re.I | re.S), src) for label, w, p, src in _RULES]
_WEIGHT = {label: max(w for lb, w, _, _ in _RULES if lb == label) for label, *_ in _RULES}
_B64 = re.compile(r"[A-Za-z0-9+/]{40,}={0,2}")


@dataclass
class GuardResult:
    score: float = 0.0
    labels: list[str] = field(default_factory=list)

    @property
    def level(self) -> str:
        return "block" if self.score >= BLOCK_AT else "flag" if self.score >= FLAG_AT else "none"


def clean_text(text: str) -> str:
    """The copy that is passed on: NFKC, no invisible or control characters. Meaning is kept."""
    return _CONTROL.sub("", _INVISIBLE.sub("", unicodedata.normalize("NFKC", text)))


def _folded(text: str) -> str:
    return re.sub(r"\s+", " ", clean_text(text).lower().translate(_FOLD))


def _decoded_runs(text: str) -> list[str]:
    out = []
    for m in _B64.findall(text)[:5]:
        try:
            raw = base64.b64decode(m + "=" * (-len(m) % 4), validate=False)
        except (binascii.Error, ValueError):
            continue
        s = raw.decode("utf-8", "ignore")
        if s and sum(ch.isprintable() or ch.isspace() for ch in s) / len(s) > 0.9:
            out.append(s)
    return out


def score_text(text: str, *, _depth: int = 0) -> GuardResult:
    if not text:
        return GuardResult()
    copies = {"raw": clean_text(text), "folded": _folded(text)}
    copies["squashed"] = re.sub(r"[^a-z]", "", copies["folded"])
    best: dict[str, float] = {}
    for label, weight, pat, src in _COMPILED:
        if pat.search(copies[src]):
            best[label] = max(best.get(label, 0), weight)
    if _depth == 0:
        for decoded in _decoded_runs(text):
            inner = score_text(decoded, _depth=1)
            if inner.labels:
                best["encoded_payload"] = 0.2
                for label in inner.labels:
                    best[label] = max(best.get(label, 0), _WEIGHT.get(label, 0.3))
    return GuardResult(score=round(min(1.0, sum(best.values())), 2), labels=sorted(best))
