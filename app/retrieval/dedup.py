"""Conservative duplicate suppression for retrieved source passages."""

from __future__ import annotations

import re


_LEADING_QUESTION_RE = re.compile(
    r"(?is)^\s*(?:(?:Question|Q\.?)\s*#?\s*\d+\s*[:.)-]?\s*|\d{1,4}[.)-]\s+)"
)


def _duplicate_signature(text: str) -> str:
    """Normalize question identifiers while retaining the passage wording."""
    value = str(text or "").casefold()
    value = re.sub(r"\b(?:question|q)\s*#?\s*\d+\b", "question <number>", value)
    value = re.sub(r"\banswer\s+for\s+question\s+\d+\b", "answer for question <number>", value)
    value = re.sub(r"\s+", " ", value)
    value = re.sub(r"[^a-z0-9<> ]+", "", value)
    return value.strip()


def _answer_body_signature(text: str) -> str | None:
    """Extract an answer body for cross-question duplicate detection.

    This is only a comparison key, never the evidence shown to the model/user.
    It supports explicit answer labels and prompt-prefixed Q&A records whose
    repeated answer body begins after a question mark or line boundary.
    """
    value = str(text or "")
    match = re.search(
        r"(?:Answer\s*:\s*|\bAnswer\s+for\s+question\s+\d+\s*[.:)-]?\s*)",
        value,
        flags=re.IGNORECASE,
    )
    if match:
        raw_body = value[match.end():]
    else:
        # Some PDFs omit an explicit "Answer:" label. If a chunk clearly
        # starts with a numbered question, compare only the text after the
        # question prompt (question mark or line boundary). This lets identical
        # template answers be de-duplicated without conflating different prompts.
        prefix = _LEADING_QUESTION_RE.match(value)
        if not prefix:
            return None
        remainder = value[prefix.end():]
        boundary = re.search(r"\?\s+|\r?\n+", remainder)
        if not boundary:
            return None
        raw_body = remainder[boundary.end():]
    body = _duplicate_signature(raw_body)
    return body if len(body) >= 40 else None


def suppress_duplicate_sources(items: list[dict]) -> tuple[list[dict], int]:
    """Remove exact or exactly repeated labelled answer bodies, best-first."""
    seen_full = set()
    seen_answers = set()
    unique = []
    suppressed = 0
    for item in items:
        comparison_text = item.get("parent_text") or item.get("text", "")
        full_signature = _duplicate_signature(comparison_text)
        answer_signature = _answer_body_signature(comparison_text)
        duplicate = bool(full_signature and full_signature in seen_full)
        if answer_signature and answer_signature in seen_answers:
            duplicate = True
        if duplicate:
            suppressed += 1
            continue
        if full_signature:
            seen_full.add(full_signature)
        if answer_signature:
            seen_answers.add(answer_signature)
        unique.append(item)
    return unique, suppressed
