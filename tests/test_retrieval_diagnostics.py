from types import SimpleNamespace


def test_duplicate_signature_normalizes_only_question_number_templates():
    from app.services.pipeline import _duplicate_signature

    first = "Question 42 Answer for question 42. The generic answer describes the same template."
    second = "Question 43 Answer for question 43. The generic answer describes the same template."
    different = "Question 43 Answer for question 43. Inheritance allows a class to reuse behavior."

    assert _duplicate_signature(first) == _duplicate_signature(second)
    assert _duplicate_signature(first) != _duplicate_signature(different)


def test_retrieval_source_deduplication_is_exact_after_question_number_normalization():
    from app.services.pipeline import _suppress_duplicate_sources

    records = [
        {"id": "a", "parent_text": "Question 42 Answer for question 42. Same placeholder explanation."},
        {"id": "b", "parent_text": "Question 43 Answer for question 43. Same placeholder explanation."},
        {"id": "c", "parent_text": "Question 44 Answer for question 44. A genuinely different explanation."},
    ]
    unique, suppressed = _suppress_duplicate_sources(records)
    assert [item["id"] for item in unique] == ["a", "c"]
    assert suppressed == 1


def test_retrieval_candidates_expose_dense_bm25_and_rrf_diagnostics(monkeypatch):
    from app.services import pipeline

    dense_row = {
        "id": "dense-1", "document_id": "doc-1", "parent_id": "parent-1",
        "page": 1, "page_start": 1, "page_end": 1, "section": "Methods",
        "text": "Dense matching passage", "metadata": {}, "score": 0.91,
    }
    lexical_row = (
        "dense-1", "Dense matching passage", "doc-1", "parent-1", 1, 1, 1,
        "Methods", {},
    )
    monkeypatch.setattr(pipeline, "ensure_embedding_model_compatible", lambda *_args: None)
    monkeypatch.setattr(pipeline, "rewrite_queries", lambda question, multi: [question])
    monkeypatch.setattr(pipeline, "embed", lambda _queries: [[0.1] * 1536])
    monkeypatch.setattr(pipeline, "vector_search", lambda *_args, **_kwargs: [dense_row])
    monkeypatch.setattr(pipeline, "rebuild_bm25", lambda _db: 1)
    monkeypatch.setattr(
        pipeline._bm25,
        "search_scored",
        lambda *_args, **_kwargs: [(lexical_row, 3.5, 1)],
    )

    candidates, queries, _status = pipeline.retrieve_candidates(
        db=object(), question="find this passage", use_multi_query=False, candidate_k=5
    )

    assert queries == ["find this passage"]
    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate["dense_rank"] == 1
    assert candidate["dense_score"] == 0.91
    assert candidate["bm25_rank"] == 1
    assert candidate["bm25_score"] == 3.5
    assert candidate["rrf_rank"] == 1
    assert candidate["rrf_score"] > 0
