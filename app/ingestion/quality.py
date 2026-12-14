"""Source-document quality diagnostics for PDF ingestion and re-indexing.

The analyzer is deterministic and deliberately read-only. It reports repeated
boilerplate, extraction coverage, OCR failures, and duplicate/template chunks;
it never edits source evidence or blocks indexing by itself.
"""

from __future__ import annotations

from collections import Counter
import re


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[])|\n+")
_QUESTION_RE = re.compile(r"(?<![A-Za-z])(?:Question|QUESTION|Q\.?)\s*#?\s*(\d{1,4})\b")
_NUMBERED_QUESTION_RE = re.compile(
    r"(?im)^[ \t]*(\d{1,3})[.)-]\s+(?="
    r"(?:what|why|how|when|where|who|which|define|describe|explain|compare|"
    r"differentiate|list|state|write|discuss|give|mention|tell|illustrate|"
    r"elaborate|identify|derive|calculate|show|prove)\b)"
)
_PLACEHOLDER_PATTERNS = {
    "generic_concept_template": re.compile(r"\bdetailed explanation of concept\b", re.I),
    "answer_number_template": re.compile(r"\banswer\s+for\s+question\s+\d+\b", re.I),
    "fixed_word_count_template": re.compile(r"\beach answer is roughly\s+\d+\s+words\b", re.I),
    "generic_real_world_template": re.compile(r"\breal[- ]world importance\b", re.I),
}


def _normalize(value: str) -> str:
    value = value.casefold()
    value = re.sub(r"\s+", " ", value)
    value = re.sub(r"[^a-z0-9 ]+", "", value)
    return value.strip()


def _template_signature(value: str) -> str:
    """Normalize question identifiers without erasing the actual passage."""
    value = _normalize(value)
    value = re.sub(r"\b(?:question|q)\s*\d+\b", "question <number>", value)
    value = re.sub(r"\banswer for question\s*\d+\b", "answer for question <number>", value)
    return value


def analyze_document_quality(pages: list[dict], chunks: list[str] | None = None) -> dict:
    """Summarize extraction coverage, repeated text, and placeholder patterns."""
    page_texts = [str(page.get("text", "") or "").strip() for page in pages]
    native_texts = [str(page.get("native_text", page.get("text", "")) or "").strip() for page in pages]
    ocr_texts = [str(page.get("ocr_text") or "").strip() for page in pages]
    nonempty_pages = sum(bool(value) for value in page_texts)
    combined = "\n".join(page_texts)
    total_chars = len(combined)
    words = re.findall(r"\b\w+\b", combined)

    sentences = []
    for fragment in _SENTENCE_SPLIT_RE.split(combined):
        normalized = _normalize(fragment)
        if len(normalized) >= 55:
            sentences.append(normalized)
    counts = Counter(sentences)
    repeated = [(sentence, count) for sentence, count in counts.items() if count > 1]
    repeated.sort(key=lambda item: (-item[1], item[0]))
    repeated_occurrences = sum(count - 1 for _, count in repeated)

    placeholder_counts = {
        name: len(pattern.findall(combined))
        for name, pattern in _PLACEHOLDER_PATTERNS.items()
    }
    placeholder_total = sum(placeholder_counts.values())
    question_numbers = [int(value) for value in _QUESTION_RE.findall(combined)]
    numbered_question_numbers = [
        int(match.group(1)) for match in _NUMBERED_QUESTION_RE.finditer(combined)
    ]
    all_question_numbers = question_numbers + numbered_question_numbers

    duplicate_chunks = 0
    template_duplicate_chunks = 0
    unique_chunks = None
    unique_template_chunks = None
    chunk_count = None
    if chunks is not None:
        normalized_chunks = [_normalize(str(item)) for item in chunks if str(item).strip()]
        template_chunks = [_template_signature(str(item)) for item in chunks if str(item).strip()]
        chunk_count = len(normalized_chunks)
        unique_chunks = len(set(normalized_chunks))
        unique_template_chunks = len(set(template_chunks))
        duplicate_chunks = chunk_count - unique_chunks
        template_duplicate_chunks = chunk_count - unique_template_chunks

    ocr_attempted_pages = sum(bool(page.get("ocr_attempted")) for page in pages)
    ocr_used_pages = sum(bool(page.get("ocr_used")) for page in pages)
    ocr_error_pages = sum(bool(page.get("ocr_error")) for page in pages)
    ocr_blank_pages = sum(
        bool(page.get("ocr_attempted")) and not bool(page.get("ocr_text")) and not bool(page.get("ocr_error"))
        for page in pages
    )
    # Count actual extracted characters, not newline separators introduced
    # only to join page-level diagnostic strings.
    native_chars = sum(len(value) for value in native_texts)
    ocr_chars = sum(len(value) for value in ocr_texts)
    text_source_counts = Counter(str(page.get("text_source") or "embedded") for page in pages)

    # These phrases are explicit template placeholders rather than domain
    # content.  When they recur across multiple numbered Q&A entries, the PDF
    # is not a usable evidence source and should not be embedded/indexed.
    strong_placeholder_total = sum(
        placeholder_counts[name]
        for name in (
            "generic_concept_template",
            "answer_number_template",
            "fixed_word_count_template",
        )
    )
    unique_question_number_count = len(set(all_question_numbers))
    has_answer_template = placeholder_counts["answer_number_template"] > 0
    has_generic_template = (
        placeholder_counts["generic_concept_template"] > 0
        or placeholder_counts["fixed_word_count_template"] > 0
    )
    blocking_reasons = []
    if (unique_question_number_count >= 2 and strong_placeholder_total >= 2) or (
        has_answer_template and has_generic_template
    ):
        blocking_reasons.append(
            "Repeated answer-template placeholder text was detected across numbered questions. "
            "The PDF does not contain substantive answers for reliable retrieval."
        )
    if not blocking_reasons and strong_placeholder_total >= 5:
        blocking_reasons.append(
            "Multiple explicit answer-template placeholders were detected. "
            "Verify or replace the source PDF before indexing."
        )

    warnings = []
    if pages and nonempty_pages < len(pages):
        warnings.append(
            f"Text was extracted from {nonempty_pages} of {len(pages)} pages; "
            "the remaining pages may be scanned or image-only."
        )
    if repeated_occurrences >= 2:
        warnings.append(
            f"Detected {repeated_occurrences} repeated sentence occurrence(s) across "
            f"{len(repeated)} repeated sentence group(s). Check for duplicated or templated source text."
        )
    if placeholder_total >= 1:
        warnings.append(
            "Placeholder-like wording was detected in the PDF. Verify the original document "
            "before trusting retrieval results."
        )
    if blocking_reasons:
        warnings.extend(reason for reason in blocking_reasons if reason not in warnings)
    if duplicate_chunks:
        warnings.append(
            f"{duplicate_chunks} indexed chunk(s) are exact text duplicates after whitespace/punctuation normalization."
        )
    if template_duplicate_chunks:
        warnings.append(
            f"{template_duplicate_chunks} chunk(s) are duplicates after normalizing question numbers; "
            "the same answer template may be repeated across question records."
        )
    if ocr_error_pages:
        warnings.append(
            f"OCR failed on {ocr_error_pages} page(s). Check that Tesseract and its language data are installed."
        )
    if ocr_blank_pages:
        warnings.append(
            f"OCR returned no text on {ocr_blank_pages} attempted page(s); inspect those pages visually."
        )

    return {
        "page_count": len(pages),
        "pages_with_text": nonempty_pages,
        "text_coverage": round(nonempty_pages / len(pages), 3) if pages else 0.0,
        "character_count": total_chars,
        "word_count": len(words),
        "native_character_count": native_chars,
        "ocr_character_count": ocr_chars,
        "ocr_attempted_pages": ocr_attempted_pages,
        "ocr_used_pages": ocr_used_pages,
        "ocr_error_pages": ocr_error_pages,
        "ocr_blank_pages": ocr_blank_pages,
        "text_source_counts": dict(text_source_counts),
        "question_marker_count": len(all_question_numbers),
        "question_numbers_preview": all_question_numbers[:20],
        "unique_question_number_count": unique_question_number_count,
        "repeated_sentence_groups": len(repeated),
        "repeated_sentence_occurrences": repeated_occurrences,
        "repeated_sentence_examples": [
            {"count": count, "text": sentence[:220]}
            for sentence, count in repeated[:3]
        ],
        "placeholder_pattern_counts": placeholder_counts,
        "placeholder_pattern_total": placeholder_total,
        "strong_placeholder_pattern_total": strong_placeholder_total,
        "indexable": not bool(blocking_reasons),
        "blocking_reasons": blocking_reasons,
        "indexed_chunk_count": chunk_count,
        "unique_chunk_count": unique_chunks,
        "duplicate_chunk_count": duplicate_chunks if chunks is not None else None,
        "unique_template_chunk_count": unique_template_chunks,
        "template_duplicate_chunk_count": template_duplicate_chunks if chunks is not None else None,
        "warnings": warnings,
        "status": "unusable" if blocking_reasons else ("warning" if warnings else "ok"),
    }


def analyze_retrieved_source_quality(items: list[dict]) -> dict:
    """Evaluate distinct retrieved parent passages before answer generation.

    This protects older indexes that were created before ingestion quality
    checks existed.  The check is deterministic and does not call an LLM.
    """
    seen = set()
    pages = []
    for index, item in enumerate(items):
        parent_id = item.get("parent_id") or item.get("id") or ("row", index)
        text = str(item.get("parent_text") or item.get("text") or "").strip()
        if not text or parent_id in seen:
            continue
        seen.add(parent_id)
        pages.append({"page": len(pages) + 1, "text": text})
    return analyze_document_quality(pages)
