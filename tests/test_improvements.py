import re
import sys
import types

import fitz

# The production requirements include the OpenAI SDK. Keep these pure local
# cache/dedup tests runnable in dependency-light test environments too.
try:
    import openai  # noqa: F401
except ImportError:
    openai_stub = types.ModuleType("openai")
    class _OpenAIException(Exception):
        pass
    class _OpenAI:
        def __init__(self, *_args, **_kwargs):
            raise RuntimeError("OpenAI SDK stub: provider calls are not used in this test")
    openai_stub.OpenAI = _OpenAI
    openai_stub.BadRequestError = type("BadRequestError", (_OpenAIException,), {})
    openai_stub.RateLimitError = type("RateLimitError", (_OpenAIException,), {})
    openai_stub.APIConnectionError = type("APIConnectionError", (_OpenAIException,), {})
    openai_stub.APITimeoutError = type("APITimeoutError", (_OpenAIException,), {})
    sys.modules["openai"] = openai_stub

from app.api.routes import _safe_pdf_filename
from app.ingestion.chunker import chunk_pages
from app.ingestion.pdf import extract_pdf
from app.ingestion.quality import analyze_document_quality
from app.services import llm
from app.retrieval.dedup import suppress_duplicate_sources


def test_force_ocr_overrides_long_but_incorrect_embedded_text(tmp_path, monkeypatch):
    path = tmp_path / "misleading-text-layer.pdf"
    doc = fitz.open()
    page = doc.new_page()
    native = (
        "Detailed explanation of concept repeated in the embedded text layer. "
        "This is deliberately longer than the OCR threshold and is not the visible answer. "
        "The embedded layer contains a lot of content to stop automatic OCR fallback."
    )
    page.insert_textbox(page.rect + (72, 72, -72, -72), native, fontsize=8)
    doc.save(path)
    doc.close()

    called = {"count": 0}

    def fake_ocr(_page):
        called["count"] += 1
        return "Visible OCR answer: Encapsulation bundles data and methods together."

    monkeypatch.setattr("app.ingestion.pdf._ocr_page", fake_ocr)

    normal_pages, _ = extract_pdf(str(path), enable_ocr=True, ocr_min_chars=80)
    assert called["count"] == 0
    assert normal_pages[0]["text_source"] == "embedded"

    forced_pages, _ = extract_pdf(
        str(path), enable_ocr=True, ocr_min_chars=80, force_ocr=True
    )
    assert called["count"] == 1
    assert " ".join(forced_pages[0]["native_text"].split()) == " ".join(native.split())
    assert "Visible OCR answer" in forced_pages[0]["ocr_text"]
    assert forced_pages[0]["text_source"] == "ocr"
    assert forced_pages[0]["text"] == forced_pages[0]["ocr_text"]


def test_plain_numbered_question_lines_are_split_into_q_and_a_units():
    pages = [{
        "page": 1,
        "text": (
            "OOP INTERVIEW QUESTIONS\n"
            "42. What is encapsulation?\n"
            "Answer: Encapsulation bundles data and methods into a class.\n"
            "43) Explain inheritance.\n"
            "Answer: Inheritance lets a class reuse another class's behavior.\n"
            "44. Define polymorphism.\n"
            "Answer: Polymorphism allows one interface to have different implementations."
        ),
    }]
    parents, children = chunk_pages(pages, parent_size=1800, child_size=900, overlap=80)

    assert len(parents) == 3
    assert len(children) == 3
    assert [c.metadata["question_number"] for c in children] == [42, 43, 44]
    assert all(c.metadata["chunking_strategy"] == "question_answer" for c in children)
    assert all(len(re.findall(r"(?:^|\n)\s*(?:42|43|44)[.)]", c.text)) <= 1 for c in children)


def test_source_quality_detects_question_number_only_template_duplicates():
    template = "Answer for question {n}. Detailed explanation of concept, examples, and purpose."
    report = analyze_document_quality(
        [{"page": 1, "text": "Question 42. A prompt. Question 43. Another prompt."}],
        [template.format(n=42), template.format(n=43)],
    )
    assert report["duplicate_chunk_count"] == 0
    assert report["template_duplicate_chunk_count"] == 1
    assert any("question numbers" in warning for warning in report["warnings"])


def test_ocr_failure_is_reported_in_quality_diagnostics():
    report = analyze_document_quality([
        {"page": 1, "text": "Some native text", "ocr_attempted": True, "ocr_error": "TesseractNotFoundError"}
    ])
    assert report["ocr_attempted_pages"] == 1
    assert report["ocr_error_pages"] == 1
    assert report["status"] == "warning"
    assert any("Tesseract" in warning for warning in report["warnings"])


def test_answer_body_duplicates_are_suppressed_across_numbered_questions():
    repeated_answer = (
        "Detailed explanation of this concept, examples and purpose relevant to the topic, "
        "with enough repeated wording to exceed the duplicate detection minimum."
    )
    sources = [
        {"id": "a", "parent_text": f"Question 42. What is one? Answer: {repeated_answer}", "rrf_score": 0.02},
        {"id": "b", "parent_text": f"Question 43. What is two? Answer: {repeated_answer}", "rrf_score": 0.01},
    ]
    unique, suppressed = suppress_duplicate_sources(sources)
    assert [item["id"] for item in unique] == ["a"]
    assert suppressed == 1


def test_query_embedding_cache_avoids_repeated_provider_calls(monkeypatch):
    llm.clear_query_embedding_cache()
    calls = []

    def fake_embed_batches(texts, task_type):
        calls.append((list(texts), task_type))
        yield [[float(index + 1)] * 1536 for index, _text in enumerate(texts)]

    monkeypatch.setattr(llm, "embed_batches", fake_embed_batches)
    first = llm.embed(["same research question"])
    second = llm.embed(["same research question"])

    assert len(calls) == 1
    assert calls[0] == (["same research question"], "RETRIEVAL_QUERY")
    assert first == second
    info = llm.query_embedding_cache_info()
    assert info["hits"] == 1
    assert info["misses"] == 1
    assert info["size"] == 1
    llm.clear_query_embedding_cache()


def test_query_embedding_cache_deduplicates_same_request_batch(monkeypatch):
    llm.clear_query_embedding_cache()
    calls = []

    def fake_embed_batches(texts, task_type):
        calls.append(list(texts))
        yield [[0.25] * 1536 for _ in texts]

    monkeypatch.setattr(llm, "embed_batches", fake_embed_batches)
    vectors = llm.embed(["repeat", "repeat"])

    assert len(calls) == 1
    assert calls[0] == ["repeat"]
    assert len(vectors) == 2
    assert vectors[0] == vectors[1]
    assert llm.query_embedding_cache_info()["misses"] == 1
    llm.clear_query_embedding_cache()


def test_upload_filename_sanitizes_windows_paths_and_reserved_characters():
    assert _safe_pdf_filename(r"C:\\Users\\Public\\paper?.PDF") == "paper_.pdf"
    assert _safe_pdf_filename("../../../../.pdf") == "document.pdf"
    assert len(_safe_pdf_filename("a" * 300 + ".pdf")) <= 164


def test_unlabelled_duplicate_answers_after_numbered_prompts_are_suppressed():
    repeated = (
        "Detailed explanation of concept, examples and purpose relevant to an OOP interview, "
        "providing clarity about how it works and why it matters in a practical software system."
    )
    sources = [
        {"id": "a", "parent_text": f"Question 42. What is encapsulation?\n{repeated}"},
        {"id": "b", "parent_text": f"Question 43. Explain inheritance?\n{repeated}"},
    ]
    unique, suppressed = suppress_duplicate_sources(sources)
    assert [item["id"] for item in unique] == ["a"]
    assert suppressed == 1


def test_forced_ocr_text_is_used_for_metadata_extraction(tmp_path, monkeypatch):
    path = tmp_path / "metadata-ocr.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Wrong hidden title from embedded text layer")
    doc.save(path)
    doc.close()

    monkeypatch.setattr(
        "app.ingestion.pdf._ocr_page",
        lambda _page: "Correct Visible OCR Research Title\nPublished 2024\nAbstract\nOCR abstract content with enough detail.",
    )
    pages, metadata = extract_pdf(
        str(path), enable_ocr=True, force_ocr=True
    )
    assert pages[0]["text_source"] == "ocr"
    assert metadata["title"] == "Correct Visible OCR Research Title"
    assert metadata["year"] == 2024


def test_pdf_inspection_reports_ocr_text_in_ocr_fields_not_native_fields(tmp_path, monkeypatch):
    path = tmp_path / "ocr-quality.pdf"
    doc = fitz.open()
    doc.new_page()
    doc.save(path)
    doc.close()
    monkeypatch.setattr(
        "app.ingestion.pdf._ocr_page",
        lambda _page: "OCR content from a scanned research document with useful extracted words.",
    )
    from scripts.inspect_pdf import inspect_pdf

    report = inspect_pdf(path, force_ocr=True, show_chunks=1)
    assert report["ocr_quality"]["ocr_character_count"] > 0
    assert report["ocr_quality"]["native_character_count"] == 0
    assert report["ocr_quality"]["ocr_used_pages"] == 1
