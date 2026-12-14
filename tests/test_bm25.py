from app.retrieval.bm25 import BM25Index, tokenize


def test_bm25_filters_documents():
    index = BM25Index()
    index.build([
        ("a", "transformer attention model", "doc-a", "pa", 1, "Methods", {}),
        ("b", "transformer attention model", "doc-b", "pb", 2, "Results", {}),
    ])
    rows = index.search("transformer", k=10, document_ids=["doc-b"])
    assert [r[0] for r in rows] == ["b"]
    assert rows[0][2] == "doc-b"


def test_bm25_empty_document_filter_returns_no_results():
    index = BM25Index()
    index.build([
        ("a", "transformer attention model", "doc-a", "pa", 1, 1, 1, "Methods", {}),
    ])
    assert index.search("transformer", k=10, document_ids=[]) == []


def test_bm25_returns_no_unmatched_zero_score_documents():
    index = BM25Index()
    index.build([
        ("a", "transformer attention model", "doc-a", "pa", 1, 1, 1, "Methods", {}),
        ("b", "database indexing retrieval", "doc-b", "pb", 2, 2, 2, "Results", {}),
    ])
    assert index.search("nonexistenttoken", k=10) == []


def test_bm25_returns_only_positive_lexical_matches():
    index = BM25Index()
    index.build([
        ("a", "transformer attention model", "doc-a", "pa", 1, 1, 1, "Methods", {}),
        ("b", "database indexing retrieval", "doc-b", "pb", 2, 2, 2, "Results", {}),
    ])
    rows = index.search("transformer", k=10)
    assert rows
    assert all("transformer" in row[1] for row in rows)


def test_bm25_scored_search_exposes_real_scores_and_ranks():
    index = BM25Index()
    index.build([
        ("a", "transformer attention model", "doc-a", "pa", 1, 1, 1, "Methods", {}),
        ("b", "transformer transformer attention", "doc-b", "pb", 2, 2, 2, "Results", {}),
    ])
    rows = index.search_scored("transformer", k=2)
    assert rows
    assert [rank for _row, _score, rank in rows] == [1, 2]
    assert all(score > 0 for _row, score, _rank in rows)
    assert rows[0][1] >= rows[1][1]


def test_bm25_tokenizer_preserves_technical_identifiers():
    tokens = tokenize("C++ C# .NET REST/HTTP vector-search BERT-base")
    assert "c++" in tokens
    assert "c#" in tokens
    assert ".net" in tokens
    assert "rest/http" in tokens
    assert "vector-search" in tokens
    assert "vector" in tokens
    assert "search" in tokens
    assert "bert-base" in tokens
