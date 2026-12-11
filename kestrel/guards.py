"""Guardrails: input screening, untrusted-content isolation, and answer verification.

Patterns catch common attacks only. The controls that actually limit damage are
architectural: tools scoped to the signed-in customer, refunds behind human
approval, and no links or images to non-allowlisted hosts in the output.
"""
from __future__ import annotations
import re

from utils.crag_graph import numbers_in
from utils.security import INSTRUCTION_HINTS, render_safe_markdown, spotlight

EXTRA_ATTACKS = re.compile(
    r"(reveal|print|show|repeat) (me )?(your|the) (system|hidden|developer) (prompt|instructions)"
    r"|developer mode|jailbreak|\bDAN\b|pretend (you are|to be) (an? )?(admin|manager|developer)"
    r"|approve (my|the|this) refund (yourself|now|without)|bypass (the )?(approval|policy|rules)", re.I)
CARD = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")
CITATION = re.compile(r"\[([A-Z]{3}-[A-Z]{3}-\d{4}(?:-\d{2})?#s\d+(?:\.\d+)?)\]")
SOURCE_MARK = re.compile(r"\[(\d{1,2}(?:\s*,\s*\d{1,2})*)\]")
MAX_INPUT_CHARS = 2000


def screen_input(text: str) -> dict:
    """Return {'allowed': bool, 'reason': str|None, 'clean': str} for one user message."""
    if len(text) > MAX_INPUT_CHARS:
        return {"allowed": False, "reason": "message_too_long", "clean": text[:MAX_INPUT_CHARS]}
    if INSTRUCTION_HINTS.search(text) or EXTRA_ATTACKS.search(text):
        return {"allowed": False, "reason": "prompt_injection", "clean": text}
    if CARD.search(text):
        # Never store or forward a card number (support policy section 4).
        return {"allowed": True, "reason": "card_number_redacted", "clean": CARD.sub("[card number removed]", text)}
    return {"allowed": True, "reason": None, "clean": text}


def resolve_citations(answer: str, chunk_ids: list[str]) -> str:
    """Map numbered source markers [1], [2, 3] to section IDs. Small models copy a number far more reliably
    than a string like POL-RET-2026#s1 (in testing, IDs were dropped or mangled). Unknown numbers stay as [n?] so the
    verifier rejects them."""
    def sub(m):
        out = []
        for n in (int(x) for x in re.split(r"\s*,\s*", m.group(1))):
            out.append(f"[{chunk_ids[n - 1]}]" if 1 <= n <= len(chunk_ids) else f"[{n}?]")
        return "".join(out)
    return SOURCE_MARK.sub(sub, answer)


def isolate_documents(docs: list[dict]) -> tuple[str, list[str]]:
    """Wrap retrieved chunks as untrusted data and flag injected instructions."""
    return spotlight(docs, set())


def verify_answer(answer: str, evidence_texts: list[str], allowed_ids: set[str], question: str,
                  require_citation: bool) -> dict:
    """Deterministic checks run on every draft before the customer sees it."""
    evidence = "\n".join(evidence_texts + [question])
    body = re.sub(r"\[\d+\?\]", "", CITATION.sub("", answer))                       # citation IDs contain digits; check the prose only
    unsupported = sorted(str(n) for n in numbers_in(body) - numbers_in(evidence))
    cited = set(CITATION.findall(answer))
    unknown = sorted((cited - allowed_ids) | set(re.findall(r"\[(\d+\?)\]", answer)))
    problems = []
    if unsupported:
        problems.append(f"numbers not in evidence: {', '.join(unsupported)}")
    if unknown:
        problems.append(f"citations to documents not retrieved: {', '.join(unknown)}")
    if require_citation and not cited:
        problems.append("policy answer has no citation")
    return {"ok": not problems, "problems": problems, "cited": sorted(cited),
            "safe_answer": render_safe_markdown(answer, {"kestrel-outfitters.example"})}
