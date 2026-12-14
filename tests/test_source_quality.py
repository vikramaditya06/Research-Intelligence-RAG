from app.ingestion.quality import analyze_document_quality


def test_source_quality_flags_repeated_placeholder_answers():
    template = (
        "Detailed explanation of concept, examples, and purpose relevant to OOP interview, "
        "such as encapsulation, inheritance, abstraction, or polymorphism, providing clarity "
        "on how it works and its real-world importance. Each answer is roughly 80 words, "
        "summarizing key points concisely for quick revision during interviews."
    )
    text = " ".join(
        f"Question {number} Answer for question {number}. {template}"
        for number in range(42, 47)
    )

    report = analyze_document_quality([{"page": 6, "text": text}])

    assert report["status"] == "unusable"
    assert report["indexable"] is False
    assert report["blocking_reasons"]
    assert report["question_marker_count"] == 5
    assert report["repeated_sentence_groups"] >= 2
    assert report["placeholder_pattern_total"] >= 5
    assert any("Placeholder-like wording" in warning for warning in report["warnings"])


def test_source_quality_does_not_flag_unique_research_sentences():
    pages = [
        {"page": 1, "text": "The proposed model uses an attention layer to encode sequences."},
        {"page": 2, "text": "Evaluation is performed on three independent benchmark datasets."},
    ]
    report = analyze_document_quality(pages)
    assert report["status"] == "ok"
    assert report["text_coverage"] == 1.0


def test_source_quality_reports_exact_duplicate_indexed_chunks():
    report = analyze_document_quality(
        [{"page": 1, "text": "A sufficiently long original source passage for testing."}],
        ["Same passage repeated with meaningful length.", "Same passage repeated with meaningful length."],
    )
    assert report["duplicate_chunk_count"] == 1
    assert report["unique_chunk_count"] == 1


def test_retrieved_legacy_index_is_blocked_when_distinct_questions_share_placeholder_answers():
    from app.ingestion.quality import analyze_retrieved_source_quality

    template = (
        "Detailed explanation of concept, examples, and purpose relevant to OOP interview, "
        "such as encapsulation, inheritance, abstraction, or polymorphism, providing clarity "
        "on how it works and its real-world importance. Each answer is roughly 80 words, "
        "summarizing key points concisely for quick revision during interviews."
    )
    items = [
        {
            "id": f"chunk-{number}",
            "parent_id": f"parent-{number}",
            "parent_text": f"Question {number} Answer for question {number}. {template}",
        }
        for number in range(42, 47)
    ]

    report = analyze_retrieved_source_quality(items)

    assert report["indexable"] is False
    assert report["status"] == "unusable"
    assert report["unique_question_number_count"] == 5


def test_retrieved_distinct_qa_answers_remain_indexable():
    from app.ingestion.quality import analyze_retrieved_source_quality

    items = [
        {
            "id": "chunk-1", "parent_id": "parent-1",
            "parent_text": "Question 1. What is encapsulation? Encapsulation bundles data and methods and controls access through a class interface.",
        },
        {
            "id": "chunk-2", "parent_id": "parent-2",
            "parent_text": "Question 2. What is inheritance? Inheritance lets a derived class reuse and extend behavior from a base class.",
        },
    ]

    report = analyze_retrieved_source_quality(items)

    assert report["indexable"] is True
    assert report["blocking_reasons"] == []


def test_upload_rejects_template_pdf_before_any_embedding_request(tmp_path, monkeypatch):
    from io import BytesIO
    from types import SimpleNamespace
    from unittest.mock import Mock

    import pytest
    from fastapi import HTTPException
    from app.api import routes
    from app.services import llm

    template = (
        "Detailed explanation of concept, examples, and purpose relevant to OOP interview, "
        "such as encapsulation, inheritance, abstraction, or polymorphism, providing clarity "
        "on how it works and its real-world importance. Each answer is roughly 80 words, "
        "summarizing key points concisely for quick revision during interviews."
    )
    extracted_text = " ".join(
        f"Question {number} Answer for question {number}. {template}"
        for number in range(42, 47)
    )
    monkeypatch.setattr(routes, "DATA_DIR", tmp_path)
    monkeypatch.setattr(routes, "ensure_embedding_model_compatible", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(routes, "extract_pdf", lambda *_args, **_kwargs: (
        [{"page": 1, "text": extracted_text}], {}
    ))
    monkeypatch.setattr(routes, "chunk_pages", lambda *_args, **_kwargs: (
        [], [SimpleNamespace(text=extracted_text)]
    ))
    monkeypatch.setattr(
        llm, "embed_batches",
        lambda *_args, **_kwargs: pytest.fail("Embedding API must not be called for a rejected source"),
    )

    db = Mock()
    db.scalar.return_value = None
    upload_file = SimpleNamespace(filename="placeholder-oop.pdf", file=BytesIO(b"%PDF-fake-test-bytes"))

    with pytest.raises(HTTPException) as exc:
        routes.upload(upload_file, False, db)

    assert exc.value.status_code == 422
    assert "repeated placeholder" in exc.value.detail["message"].lower()
    assert exc.value.detail["source_quality"]["indexable"] is False
    db.add.assert_not_called()
    db.rollback.assert_called_once()


def test_flattened_user_style_qa_text_is_split_but_rejected_as_placeholder_content():
    from app.ingestion.chunker import chunk_pages

    template = (
        "Detailed explanation of concept, examples, and purpose relevant to OOP interview, "
        "such as encapsulation, inheritance, abstraction, or polymorphism, providing clarity "
        "on how it works and its real-world importance. Each answer is roughly 80 words, "
        "summarizing key points concisely for quick revision during interviews."
    )
    flattened = " ".join(
        f"{template} Question {number} Answer for question {number}. {template}"
        for number in range(42, 47)
    )
    pages = [{"page": 6, "text": flattened}]

    parents, children = chunk_pages(pages, parent_size=1800, child_size=900, overlap=120)
    report = analyze_document_quality(pages, [chunk.text for chunk in children])

    assert [parent.metadata.get("question_number") for parent in parents if parent.metadata.get("question_number")] == [42, 43, 44, 45, 46]
    assert report["indexable"] is False
    assert report["status"] == "unusable"
