import re
import uuid
from dataclasses import dataclass


@dataclass
class ParentRecord:
    id: str
    text: str
    page_start: int
    page_end: int
    section: str | None
    metadata: dict


@dataclass
class ChunkRecord:
    text: str
    page: int
    page_start: int
    page_end: int
    section: str | None
    parent_id: str
    metadata: dict


_HEADING_RE = re.compile(r"^(?:(?:\d+(?:\.\d+)*\.?)\s+)?[A-Z][A-Za-z0-9 ,:/&()'\-–—.]{2,100}$")
_ABBREVIATIONS = {"e.g.", "i.e.", "etc.", "et al.", "fig.", "eq.", "dr.", "mr.", "mrs.", "ms.", "prof.", "vs.", "no.", "u.s.", "u.k."}
# Deliberately case-sensitive for "Question"/"QUESTION" so that an ordinary
# reference such as "the question 42 is discussed below" is not mistaken for
# the start of a new Q&A record.  The pattern supports common exported-PDF
# forms such as "Question 12", "QUESTION 12:" and "Q12.".
_QUESTION_MARKER_RE = re.compile(
    r"(?<![A-Za-z])(?:Question|QUESTION|Q\.?)\s*#?\s*(\d{1,4})(?=\b|\s*[:.)-])"
)
# Some PDFs split or corrupt a question heading at a page boundary (for example,
# ``Question &`` at the end of one page followed by ``Answer for question 8``
# at the start of the next). Use the answer label as a fallback boundary only
# when a valid question heading/prompt for that number is absent.
_ANSWER_QUESTION_MARKER_RE = re.compile(
    r"(?<![A-Za-z])Answer\s+for\s+question\s*#?\s*(\d{1,4})(?=\b|\s*[:.)-])",
    re.IGNORECASE,
)
# Common question banks also number prompts as "42. What is ...?" or
# "42) Explain ..." without spelling out the word Question. Match only at a
# physical extracted line start and require a question-like lead verb to avoid
# treating numbered headings, years, citations, or ordinary lists as Q&A.
_NUMBERED_QUESTION_LINE_RE = re.compile(
    r"(?im)^[ \t]*(\d{1,3})[.)-]\s+(?="
    r"(?:what|why|how|when|where|who|which|define|describe|explain|compare|"
    r"differentiate|list|state|write|discuss|give|mention|tell|illustrate|"
    r"elaborate|identify|derive|calculate|show|prove)\b)"
)


def is_heading(line: str) -> bool:
    s = re.sub(r"\s+", " ", line.strip())
    if not s or len(s) > 110 or len(s.split()) > 14 or s.endswith((".", ",", ";", ":")):
        return False
    # A numbered interview question is content, not a section heading.  Treat
    # it as a Q&A boundary later so the question and its answer stay together.
    if _QUESTION_MARKER_RE.match(s):
        return False
    if not _HEADING_RE.match(s):
        return False
    if re.match(r"^\d+(?:\.\d+)*\.?\s+", s):
        return True
    letters = [ch for ch in s if ch.isalpha()]
    if letters and sum(ch.isupper() for ch in letters) / len(letters) >= 0.70:
        return True
    words = [w.strip("()[]{}") for w in s.split() if w.strip("()[]{}")]
    significant = [w for w in words if w.lower() not in {"a", "an", "the", "and", "or", "of", "to", "in", "for", "on", "with"}]
    return bool(significant) and all(w[:1].isupper() for w in significant if w)


def _sentence_spans(text: str):
    spans = []
    start = 0
    for match in re.finditer(r"[.!?]+(?=\s+|$)", text):
        end = match.end()
        prefix = text[start:end].rstrip()
        if not prefix:
            continue
        last_token = prefix.split()[-1].lower()
        if last_token in _ABBREVIATIONS:
            continue
        if match.start() > 0 and match.end() < len(text):
            left, right = text[match.start() - 1], text[match.end()]
            if left.isdigit() and right.isdigit():
                continue
        value = text[start:end].strip()
        if value:
            left_trim = len(text[start:end]) - len(text[start:end].lstrip())
            right_trim = len(text[start:end].rstrip())
            spans.append((value, start + left_trim, start + right_trim))
        start = end
    tail = text[start:].strip()
    if tail:
        left_trim = len(text[start:]) - len(text[start:].lstrip())
        spans.append((tail, start + left_trim, len(text)))
    return spans


def _word_spans(text: str):
    return [(m.group(), m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def _page_for_offset(page_ranges, offset):
    for page, start, end in page_ranges:
        if start <= offset < end:
            return page
    if page_ranges and offset == page_ranges[-1][2]:
        return page_ranges[-1][0]
    return page_ranges[-1][0] if page_ranges else 1


def _pages_for_span(page_ranges, start, end):
    pages = [page for page, ps, pe in page_ranges if start < pe and end > ps]
    if not pages:
        p = _page_for_offset(page_ranges, start)
        return p, p
    return min(pages), max(pages)


def _relative_page_ranges(page_ranges, start, end, text_length):
    """Return page spans relative to a chunk's own text coordinates."""
    ranges = []
    for page, ps, pe in page_ranges:
        if ps >= end or pe <= start:
            continue
        ranges.append((page, max(0, ps - start), min(text_length, pe - start)))
    return ranges


def _question_answer_spans(text: str):
    """Return numbered Q&A spans, recovering damaged question headings.

    Primary boundaries are explicit ``Question N`` / ``Q.N`` headings and
    numbered question prompts.  If a PDF loses a heading at a page boundary,
    ``Answer for question N`` is used as a fallback boundary for that number.
    Explicit question headings always win over their corresponding answer
    labels, so a normal Q&A record is never split into two records.

    The detector activates only for at least two unique, monotonically
    increasing question numbers. Coordinates refer to the original text.
    """
    candidates: dict[int, list[tuple[int, str]]] = {}

    for match in _QUESTION_MARKER_RE.finditer(text):
        number = int(match.group(1))
        candidates.setdefault(number, []).append((match.start(), "question_heading"))

    for match in _NUMBERED_QUESTION_LINE_RE.finditer(text):
        number = int(match.group(1))
        candidates.setdefault(number, []).append((match.start(), "numbered_prompt"))

    for match in _ANSWER_QUESTION_MARKER_RE.finditer(text):
        number = int(match.group(1))
        candidates.setdefault(number, []).append((match.start(), "answer_fallback"))

    if len(candidates) < 2:
        return []

    # Prefer actual question/prompt headings. Only fall back to the answer
    # label where the PDF did not yield a usable heading for that question.
    selected = []
    for number, options in candidates.items():
        primary = [item for item in options if item[1] != "answer_fallback"]
        selected.append((min(primary or options, key=lambda item: item[0])[0], number,
                         min(primary or options, key=lambda item: item[0])[1]))
    selected.sort(key=lambda item: item[0])

    numbers = [item[1] for item in selected]
    if len(set(numbers)) != len(numbers) or any(
        right <= left for left, right in zip(numbers, numbers[1:])
    ):
        return []

    spans = []
    first_start = selected[0][0]
    prefix = text[:first_start]
    if prefix.strip():
        # Preserve introductory text before the first numbered question.
        spans.append((0, first_start, None))

    for index, (start, number, _kind) in enumerate(selected):
        end = selected[index + 1][0] if index + 1 < len(selected) else len(text)
        # When a question heading was visibly damaged (e.g. ``Question &``),
        # trim that orphaned fragment from the preceding answer. The answer
        # label for the next number is the reliable boundary in this case.
        if index + 1 < len(selected) and selected[index + 1][2] == "answer_fallback":
            dangling = re.search(r"(?i)\bQuestion\s*[&:#]?\s*$", text[start:end])
            if dangling:
                end = start + dangling.start()
        if text[start:end].strip():
            spans.append((start, end, number))

    return spans if len(spans) >= 2 else []


def _section_records(pages):
    current_section = "Unknown"
    lines = []
    for page in pages:
        for raw in page["text"].splitlines():
            line = raw.strip()
            if not line:
                if lines and lines[-1][0] != "":
                    lines.append(("", page["page"]))
                continue
            if is_heading(line):
                if lines:
                    yield current_section, lines
                    lines = []
                current_section = line
            else:
                lines.append((line, page["page"]))
    if lines:
        yield current_section, lines


def _build_section_text(lines):
    pieces = []
    page_ranges = []
    pos = 0
    first = True
    for line, page in lines:
        if not line:
            if pieces and pieces[-1] != "\n":
                pieces.append("\n")
                pos += 1
            continue
        # Preserve physical line boundaries from PDF extraction. This makes
        # list/question structure recoverable while sentence chunking remains
        # whitespace tolerant and page offsets stay deterministic.
        if not first and pieces and pieces[-1] != "\n":
            pieces.append("\n")
            pos += 1
        start = pos
        pieces.append(line)
        pos += len(line)
        page_ranges.append((page, start, pos))
        first = False
    return "".join(pieces), page_ranges


def _split_by_words(text: str, start: int, end: int, size: int, overlap: int):
    """Split a span at word boundaries, hard-splitting oversized tokens.

    Character limits are strict: URLs, hashes, minified text and other tokens
    without whitespace cannot create an oversized parent or child chunk.
    """
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("size must be positive and overlap must be smaller than size")

    words = [(w, a, b) for w, a, b in _word_spans(text) if a >= start and b <= end]
    if not words:
        return []

    result = []
    i = 0
    while i < len(words):
        word, word_start, word_end = words[i]

        # A single unbroken token can exceed the limit. Split only that token,
        # retaining the configured overlap and ensuring forward progress.
        if word_end - word_start > size:
            segment_start = word_start
            step = size - overlap
            while segment_start < word_end:
                segment_end = min(word_end, segment_start + size)
                result.append((text[segment_start:segment_end], segment_start, segment_end))
                if segment_end == word_end:
                    break
                segment_start += step
            i += 1
            continue

        chunk_start = word_start
        j = i
        while j + 1 < len(words) and words[j + 1][2] - chunk_start <= size:
            j += 1
        chunk_end = words[j][2]
        result.append((text[chunk_start:chunk_end].strip(), chunk_start, chunk_end))
        if chunk_end >= end:
            break

        target = max(chunk_start + 1, chunk_end - overlap)
        next_i = i + 1
        while next_i < len(words) and words[next_i][1] < target:
            next_i += 1
        i = max(i + 1, next_i)

    return result


def _make_parents(text, page_ranges, section, parent_size):
    spans = _sentence_spans(text) or [(text, 0, len(text))]
    parents = []
    i = 0
    while i < len(spans):
        start = spans[i][1]
        j = i
        while j + 1 < len(spans) and spans[j + 1][2] - start <= parent_size:
            j += 1
        end = spans[j][2]
        pieces = _split_by_words(text, start, end, parent_size, 0) if end - start > parent_size and i == j else [(text[start:end].strip(), start, end)]
        for parent_text, ps, pe in pieces:
            if not parent_text:
                continue
            # Correct for stripping whitespace at the parent boundaries.
            leading = len(text[ps:pe]) - len(text[ps:pe].lstrip())
            actual_start = ps + leading
            actual_end = pe - (len(text[ps:pe]) - len(text[ps:pe].rstrip()))
            parent_text = text[actual_start:actual_end]
            page_start, page_end = _pages_for_span(page_ranges, actual_start, actual_end)
            rel_ranges = _relative_page_ranges(page_ranges, actual_start, actual_end, len(parent_text))
            parents.append((parent_text, page_start, page_end, actual_start, actual_end, rel_ranges))
        i = j + 1
    return parents


def _child_chunks(text, page_ranges, child_size, overlap):
    spans = _sentence_spans(text) or [(text, 0, len(text))]
    chunks = []
    i = 0
    while i < len(spans):
        start = spans[i][1]
        j = i
        while j + 1 < len(spans) and spans[j + 1][2] - start <= child_size:
            j += 1
        end = spans[j][2]
        if end - start > child_size and i == j:
            chunks.extend(_split_by_words(text, start, end, child_size, overlap))
            i = j + 1
            continue
        raw = text[start:end]
        leading = len(raw) - len(raw.lstrip())
        trailing = len(raw) - len(raw.rstrip())
        actual_start = start + leading
        actual_end = end - trailing
        chunks.append((text[actual_start:actual_end], actual_start, actual_end))
        if j == len(spans) - 1:
            break
        if overlap <= 0:
            i = j + 1
            continue
        target = max(start + 1, end - overlap)
        # Choose the earliest sentence whose end reaches the target. This
        # preserves a real sentence-level overlap instead of always jumping to j+1.
        next_i = j
        while next_i > i and spans[next_i - 1][2] > target:
            next_i -= 1
        # If the target falls inside the final sentence, retain that sentence;
        # otherwise retain the latest preceding sentence that overlaps target.
        i = max(i + 1, next_i)
    output = []
    for piece, start, end in chunks:
        if not piece:
            continue
        ps, pe = _pages_for_span(page_ranges, start, end)
        output.append((piece, ps, pe, start, end))
    return output


def chunk_pages(pages: list[dict], parent_size: int = 1800, child_size: int = 900, overlap: int = 120):
    if parent_size <= 0 or child_size <= 0 or overlap < 0 or overlap >= child_size:
        raise ValueError("Invalid chunk sizes/overlap")
    if parent_size < child_size:
        raise ValueError("parent_size must be >= child_size")
    parents, children = [], []
    for section, lines in _section_records(pages):
        text, page_ranges = _build_section_text(lines)
        if not text:
            continue
        qa_spans = _question_answer_spans(text)
        if qa_spans:
            units = []
            for unit_start, unit_end, question_number in qa_spans:
                unit_text = text[unit_start:unit_end]
                unit_ranges = _relative_page_ranges(
                    page_ranges, unit_start, unit_end, unit_end - unit_start
                )
                units.append((unit_text, unit_ranges, question_number, "question_answer"))
        else:
            units = [(text, page_ranges, None, "section_aware")]

        for unit_text, unit_page_ranges, question_number, strategy in units:
            for parent_text, ps, pe, start, end, parent_page_ranges in _make_parents(
                unit_text, unit_page_ranges, section, parent_size
            ):
                parent_id = str(uuid.uuid4())
                parent_metadata = {
                    "section": section,
                    "page_start": ps,
                    "page_end": pe,
                    "chunking_strategy": strategy,
                    # Coordinates are relative to parent_text.
                    "parent_page_ranges": [[p, a, b] for p, a, b in parent_page_ranges],
                }
                if question_number is not None:
                    parent_metadata["question_number"] = question_number
                parents.append(ParentRecord(parent_id, parent_text, ps, pe, section, parent_metadata))
                for piece, cps, cpe, cstart, cend in _child_chunks(
                    parent_text, parent_page_ranges, child_size, overlap
                ):
                    child_ranges = _relative_page_ranges(
                        parent_page_ranges, cstart, cend, cend - cstart
                    )
                    child_metadata = {
                        "page": cps,
                        "page_start": cps,
                        "page_end": cpe,
                        "section": section,
                        "parent_page_start": ps,
                        "parent_page_end": pe,
                        "chunking_strategy": strategy,
                        # Coordinates are relative to this child chunk's text.
                        "child_page_ranges": [[p, a, b] for p, a, b in child_ranges],
                    }
                    if question_number is not None:
                        child_metadata["question_number"] = question_number
                    children.append(ChunkRecord(
                        piece, cps, cps, cpe, section, parent_id, child_metadata
                    ))
    return parents, children
