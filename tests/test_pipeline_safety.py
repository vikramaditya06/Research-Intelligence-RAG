import pytest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_citation_repair_only_accepts_verified_repair():
    source = (PROJECT_ROOT / "app/services/pipeline.py").read_text(encoding="utf-8")
    assert 'if repaired_verification.get("valid"):' in source
    assert 'answer, verification = original_answer, original_verification' in source


def test_pipeline_keeps_retrieval_and_context_page_ranges():
    source = (PROJECT_ROOT / "app/services/pipeline.py").read_text(encoding="utf-8")
    assert 'item["retrieval_page_start"]' in source
    assert 'item["context_page_start"]' in source
    assert 'evidence_page_start' in source


def test_compression_disabled_has_verified_evidence_fallback():
    source = (PROJECT_ROOT / "app/services/pipeline.py").read_text(encoding="utf-8")
    assert 'if not str(source.get("evidence", "")).strip():' in source
    assert 'source["evidence"] = str(source.get("text", ""))' in source
    assert 'source["evidence_verified"] = bool(source["evidence"].strip())' in source


def test_json_generation_only_falls_back_for_response_format_compatibility():
    source = (PROJECT_ROOT / "app/services/llm.py").read_text(encoding="utf-8")
    assert 'except BadRequestError as exc:' in source
    assert 'if not _response_format_unsupported(exc):' in source


def test_embedding_client_is_reused_across_batches():
    source = (PROJECT_ROOT / "app/services/llm.py").read_text(encoding="utf-8")
    assert 'api_client = client()' in source
    assert 'api_client.embeddings.create' in source
    assert 'client().embeddings.create' not in source


def test_embedding_batches_are_streaming():
    source = (PROJECT_ROOT / "app/services/llm.py").read_text(encoding="utf-8")
    assert 'def embed_batches(' in source
    assert 'yield _embed_batch(api_client, batch, task_type)' in source


def test_upload_uses_streaming_embedding_batches():
    source = (PROJECT_ROOT / "app/api/routes.py").read_text(encoding="utf-8")
    assert "embed_batches," in source
    assert "ProviderQuotaExhausted" in source
    assert "ProviderTemporaryUnavailable" in source
    assert 'embed_batches((c.text for c in chunks), task_type="RETRIEVAL_DOCUMENT")' in source
    assert 'vectors = embed([c.text for c in chunks])' not in source


def test_upload_handles_concurrent_duplicate_without_deleting_winner():
    source = (PROJECT_ROOT / "app/api/routes.py").read_text(encoding="utf-8")
    assert 'except IntegrityError:' in source
    assert 'existing = db.scalar(select(Document).where(Document.file_hash == file_hash))' in source
    assert 'if path != Path(existing.path):' in source


def test_pdf_validation_uses_canonical_open_document_validation():
    source = (PROJECT_ROOT / "app/ingestion/pdf.py").read_text(encoding="utf-8")
    assert 'def _validate_open_document(' in source
    assert '_validate_open_document(doc, max_pages)' in source
    assert 'validate_pdf_bytes(content)' not in (PROJECT_ROOT / "app/api/routes.py").read_text(encoding="utf-8")


def test_llm_retry_does_not_retry_bad_request():
    source = (PROJECT_ROOT / "app/services/llm.py").read_text(encoding="utf-8")
    retry_source = source[source.index("def _with_retry"):source.index("def embed_batches")]
    assert "except BadRequestError:" in retry_source


def test_citation_audit_failure_does_not_trigger_repair():
    source = (PROJECT_ROOT / "app/services/pipeline.py").read_text(encoding="utf-8")
    assert 'not verification.get("audit_unavailable")' in source


def test_pdf_validation_is_page_limit_aware():
    source = (PROJECT_ROOT / "app/ingestion/pdf.py").read_text(encoding="utf-8")
    assert 'b"%PDF-" not in content[:1024]' in source
    assert 'page_count > max_pages' in source


def test_ready_uses_dynamic_alembic_heads():
    source = (PROJECT_ROOT / "app/api/routes.py").read_text(encoding="utf-8")
    assert 'ScriptDirectory.from_config' in source
    assert '.get_heads()' in source
    assert 'db_versions != heads' in source
    assert 'EXPECTED_SCHEMA_REVISION' not in source


def test_query_has_explicit_no_vector_stage_statuses():
    source = (PROJECT_ROOT / "app/services/pipeline.py").read_text(encoding="utf-8")
    assert 'stage_status["multi_query"] = "skipped_no_vector"' in source
    assert 'stage_status["hyde"] = "skipped_no_vector"' in source


def test_ranking_metadata_preserves_rrf_fallback_semantics():
    source = (PROJECT_ROOT / "app/services/pipeline.py").read_text(encoding="utf-8")
    assert '"rrf_rank": rank' in source
    assert '"rrf_score": float(rrf_score)' in source
    assert '"ranking_source": "rrf"' in source
    assert '"ranking_source": "reranker"' in source


def test_compression_status_distinguishes_configured_used_and_fallback():
    source = (PROJECT_ROOT / "app/services/pipeline.py").read_text(encoding="utf-8")
    assert '"configured": True, "used": True, "status": "used"' in source
    assert '"configured": True, "used": False, "status": "fallback"' in source
    assert 'source["source_representation"] = source_representation' in source


def test_storage_reconciliation_does_not_delete_arbitrary_user_pdfs():
    source = (PROJECT_ROOT / "app/services/storage.py").read_text(encoding="utf-8")
    assert 'def _file_matches_sha256' in source
    assert 'len(expected) != 64' in source
    assert 'digest.hexdigest() == expected' in source
    assert '_is_application_owned_pdf' in source
    assert '_file_matches_sha256(current, doc.file_hash)' in source


def test_startup_storage_reconciliation_exists():
    source = (PROJECT_ROOT / "app/services/storage.py").read_text(encoding="utf-8")
    assert 'def reconcile_document_storage' in source
    assert '.uploading' in source
    main = (PROJECT_ROOT / "app/main.py").read_text(encoding="utf-8")
    assert 'async def lifespan' in main and 'reconcile_document_storage' in main


def test_invalid_pdf_errors_are_returned_as_422():
    source = (PROJECT_ROOT / "app/api/routes.py").read_text(encoding="utf-8")
    assert 'except ValueError as exc:' in source
    assert 'raise HTTPException(422, str(exc)) from exc' in source


def test_embedding_dimension_cannot_diverge_from_migration_schema():
    source = (PROJECT_ROOT / "app/core/config.py").read_text(encoding="utf-8")
    assert 'EMBEDDING_DIMENSION must be 1536' in source
    assert 'if value != 1536:' in source


def test_health_and_ready_have_distinct_roles():
    source = (PROJECT_ROOT / "app/api/routes.py").read_text(encoding="utf-8")
    assert 'def health()' in source and 'return {"status": "ok"}' in source
    assert 'def ready(' in source and 'HTTPException(503' in source


def test_vector_search_uses_database_distance_value():
    source = (PROJECT_ROOT / "app/retrieval/vector.py").read_text(encoding="utf-8")
    assert 'distance = Chunk.embedding.cosine_distance(qvec).label("distance")' in source
    assert 'select(Chunk, distance)' in source
    assert '1.0 - float(distance_value)' in source
    assert 'r.embedding.cosine_distance' not in source


def test_ready_checks_critical_schema_and_vector_dimension():
    source = (PROJECT_ROOT / "app/api/routes.py").read_text(encoding="utf-8")
    assert "information_schema.columns" in source
    assert "documents" in source and "parent_chunks" in source and "chunks" in source
    assert "chunks.embedding" in source
    assert "format_type(a.atttypid, a.atttypmod)" in source
    assert "settings.embedding_dimension" in source


def test_pdf_has_single_public_extraction_entrypoint():
    source = (PROJECT_ROOT / "app/ingestion/pdf.py").read_text(encoding="utf-8")
    assert "def validate_pdf_bytes" not in source
    assert "def extract_pdf" in source


def test_chunk_page_ranges_have_explicit_coordinate_systems():
    source = (PROJECT_ROOT / "app/ingestion/chunker.py").read_text(encoding="utf-8")
    assert '"parent_page_ranges"' in source
    assert '"child_page_ranges"' in source
    assert '"page_ranges"' not in source


def test_evidence_locator_checks_all_occurrences_and_prefers_retrieved_child():
    source = (PROJECT_ROOT / "app/services/pipeline.py").read_text(encoding="utf-8")
    assert "def _matching_spans" in source
    assert "for span in matches" in source
    assert '"retrieved_child"' in source
    assert '"context_preferred"' in source


def test_evaluator_marks_reranker_failure_unavailable():
    source = (PROJECT_ROOT / "scripts/evaluate.py").read_text(encoding="utf-8")
    assert '"status": "unavailable"' in source
    assert '"metrics": None' in source
    assert "Never report fallback RRF results as reranker benchmark results" in source


def test_pipeline_uses_clear_default_top_k_and_rerank_pool_multiplier():
    config = (PROJECT_ROOT / "app/core/config.py").read_text(encoding="utf-8")
    pipeline = (PROJECT_ROOT / "app/services/pipeline.py").read_text(encoding="utf-8")
    assert "default_top_k: int = Field(default=8" in config
    assert "settings.default_top_k" in pipeline
    assert "rerank_pool_multiplier = 3" in pipeline
    assert "settings.top_k_rerank" not in pipeline


def _import_pipeline_with_missing_package_stubs():
    """Load the orchestration module when optional DB/provider packages are absent.

    This does not fake pipeline behavior; it only supplies import-time type
    declarations. All pipeline stages are explicitly mocked in the test.
    """
    import importlib
    import importlib.util
    import sys
    import types

    if "pgvector" not in sys.modules and importlib.util.find_spec("pgvector") is None:
        from sqlalchemy import func
        from sqlalchemy.types import UserDefinedType

        class TestVector(UserDefinedType):
            def __init__(self, dimensions):
                self.dimensions = dimensions

            def get_col_spec(self, **_kwargs):
                return f"vector({self.dimensions})"

            def cosine_distance(self, other):
                return func.cosine_distance(self, other)

        pgvector_package = types.ModuleType("pgvector")
        pgvector_package.__path__ = []
        pgvector_sqlalchemy = types.ModuleType("pgvector.sqlalchemy")
        pgvector_sqlalchemy.Vector = TestVector
        sys.modules["pgvector"] = pgvector_package
        sys.modules["pgvector.sqlalchemy"] = pgvector_sqlalchemy

    if "openai" not in sys.modules and importlib.util.find_spec("openai") is None:
        openai_package = types.ModuleType("openai")
        class OpenAI:
            def __init__(self, **_kwargs):
                pass
        class ProviderError(Exception):
            pass
        openai_package.OpenAI = OpenAI
        openai_package.BadRequestError = ProviderError
        openai_package.APIError = ProviderError
        openai_package.RateLimitError = ProviderError
        openai_package.APIConnectionError = ProviderError
        openai_package.APITimeoutError = ProviderError
        sys.modules["openai"] = openai_package

    return importlib.import_module("app.services.pipeline")


def test_mocked_end_to_end_pipeline_without_external_services(monkeypatch):
    pipeline = _import_pipeline_with_missing_package_stubs()

    class DummyDB:
        pass

    candidates = [{
        "id": "c1", "text": "The model achieves 92% accuracy.",
        "document_id": "d1", "parent_id": "p1", "page": 5,
        "page_start": 5, "page_end": 5, "section": "Results",
        "metadata": {"child_page_ranges": [[5, 0, 33]]},
        "rrf_rank": 1, "rrf_score": 1.0, "ranking_source": "rrf",
    }]

    monkeypatch.setattr(pipeline, "retrieve_candidates", lambda *args, **kwargs: (candidates, ["question"], {"multi_query": "disabled", "hyde": "disabled"}))
    monkeypatch.setattr(pipeline, "rerank", lambda q, cs, k: cs[:k])
    monkeypatch.setattr(pipeline, "_parent_expand", lambda db, cs, document_ids=None: [{
        **cs[0], "parent_text": cs[0]["text"], "parent_page_start": 5, "parent_page_end": 5,
        "parent_section": "Results", "parent_metadata": {"parent_page_ranges": [[5, 0, 33]]},
    }])
    monkeypatch.setattr(pipeline, "generate", lambda *args, **kwargs: "The model achieves 92% accuracy [S1].")

    monkeypatch.setattr(pipeline.settings, "enable_compression", False)
    monkeypatch.setattr(pipeline.settings, "enable_citation_audit", False)

    result = pipeline.answer_question(DummyDB(), "question", top_k=1)
    assert result["answer"].endswith("[S1].")
    assert result["sources"][0]["source_representation"] == "retrieved"
    assert result["sources"][0]["evidence_verified"] is True
    assert result["sources"][0]["evidence_page_start"] == 5
    assert result["pipeline_status"]["compression"]["status"] == "disabled"


def test_bm25_rebuild_and_search_are_serialized():
    source = (PROJECT_ROOT / "app/services/pipeline.py").read_text(encoding="utf-8")
    assert "_bm25_lock = RLock()" in source
    assert "with _bm25_lock:" in source
    assert "_bm25_built_generation == _bm25_generation" in source


def test_multi_query_failure_is_visible_to_pipeline_fallback():
    query_source = (PROJECT_ROOT / "app/services/query.py").read_text(encoding="utf-8")
    pipeline_source = (PROJECT_ROOT / "app/services/pipeline.py").read_text(encoding="utf-8")
    assert "Exceptions intentionally propagate" in query_source
    assert 'stage_status["multi_query"] = "fallback"' in pipeline_source



def test_gemini_embedding_adapter_requests_schema_dimensions_and_task_types(monkeypatch):
    pipeline = _import_pipeline_with_missing_package_stubs()
    from app.services import llm
    import sys
    import types

    calls = []

    class FakeConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeHttpOptions:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeModels:
        def embed_content(self, **kwargs):
            calls.append(kwargs)
            return types.SimpleNamespace(
                embeddings=[types.SimpleNamespace(values=[0.01] * 1536) for _ in kwargs["contents"]]
            )

    class FakeGeminiClient:
        def __init__(self, api_key, http_options=None):
            assert api_key == "test-key"
            assert http_options.kwargs["timeout"] > 0
            self.models = FakeModels()

    fake_google = types.ModuleType("google")
    fake_google.__path__ = []
    fake_genai = types.ModuleType("google.genai")
    fake_genai.Client = FakeGeminiClient
    fake_types = types.ModuleType("google.genai.types")
    fake_types.EmbedContentConfig = FakeConfig
    fake_types.HttpOptions = FakeHttpOptions
    fake_google.genai = fake_genai
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)

    monkeypatch.setattr(llm.settings, "openai_api_key", "")
    monkeypatch.setattr(llm.settings, "gemini_api_key", "test-key")
    monkeypatch.setattr(llm.settings, "openai_base_url", None)
    monkeypatch.setattr(llm.settings, "embedding_model", "gemini-embedding-001")
    monkeypatch.setattr(llm.settings, "embedding_batch_size", 2)

    batches = list(llm.embed_batches(
        ["document one", "document two"],
        task_type="RETRIEVAL_DOCUMENT",
    ))
    assert len(batches) == 1 and len(batches[0]) == 2
    assert len(batches[0][0]) == 1536
    assert calls[0]["config"].kwargs == {
        "output_dimensionality": 1536,
        "task_type": "RETRIEVAL_DOCUMENT",
    }

    query = llm.embed(["research question"], task_type="RETRIEVAL_QUERY")
    assert len(query) == 1 and len(query[0]) == 1536
    assert calls[-1]["config"].kwargs["task_type"] == "RETRIEVAL_QUERY"

    with pytest.raises(RuntimeError, match="never truncated or padded"):
        llm._validate_embedding_vectors([[0.1] * 3072], 1)



def test_retry_handles_native_google_api_transient_statuses(monkeypatch):
    _import_pipeline_with_missing_package_stubs()
    from app.services import llm

    class GeminiAPIError(Exception):
        def __init__(self, code):
            super().__init__(f"provider status {code}")
            self.code = code

    waits = []
    monkeypatch.setattr(llm.time, "sleep", waits.append)
    calls = {"count": 0}

    def flaky_operation():
        calls["count"] += 1
        if calls["count"] == 1:
            raise GeminiAPIError(503)
        return "success"

    assert llm._with_retry(flaky_operation, attempts=3) == "success"
    assert calls["count"] == 2
    assert waits == [1]


def test_retry_does_not_retry_permanent_google_api_errors(monkeypatch):
    _import_pipeline_with_missing_package_stubs()
    from app.services import llm

    class GeminiAPIError(Exception):
        code = 400

    calls = {"count": 0}
    monkeypatch.setattr(llm.time, "sleep", lambda _delay: pytest.fail("must not sleep"))

    def invalid_operation():
        calls["count"] += 1
        raise GeminiAPIError("invalid request")

    with pytest.raises(GeminiAPIError):
        llm._with_retry(invalid_operation, attempts=3)
    assert calls["count"] == 1


def test_retry_requires_positive_attempt_count():
    _import_pipeline_with_missing_package_stubs()
    from app.services import llm

    with pytest.raises(ValueError, match="attempts must be positive"):
        llm._with_retry(lambda: "not called", attempts=0)


def test_retry_does_not_retry_authentication_or_other_permanent_statuses(monkeypatch):
    _import_pipeline_with_missing_package_stubs()
    from app.services import llm

    class GeminiAPIError(Exception):
        code = 401

    calls = {"count": 0}
    monkeypatch.setattr(llm.time, "sleep", lambda _delay: pytest.fail("must not sleep"))

    def unauthorized_operation():
        calls["count"] += 1
        raise GeminiAPIError("unauthorized")

    with pytest.raises(GeminiAPIError):
        llm._with_retry(unauthorized_operation, attempts=3)
    assert calls["count"] == 1


def test_gemini_embedding_2_uses_one_content_object_per_text_and_task_prefixes(monkeypatch):
    _import_pipeline_with_missing_package_stubs()
    from app.services import llm
    import sys
    import types

    calls = []

    class FakePart:
        @staticmethod
        def from_text(text):
            return types.SimpleNamespace(text=text)

    class FakeContent:
        def __init__(self, role, parts):
            self.role = role
            self.parts = parts

    class FakeConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeHttpOptions:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeModels:
        def embed_content(self, **kwargs):
            calls.append(kwargs)
            return types.SimpleNamespace(
                embeddings=[
                    types.SimpleNamespace(values=[0.02] * 1536)
                    for _ in kwargs["contents"]
                ]
            )

    class FakeGeminiClient:
        def __init__(self, api_key, http_options=None):
            assert api_key == "test-key"
            assert http_options.kwargs["timeout"] > 0
            self.models = FakeModels()

    fake_google = types.ModuleType("google")
    fake_google.__path__ = []
    fake_genai = types.ModuleType("google.genai")
    fake_genai.Client = FakeGeminiClient
    fake_types = types.ModuleType("google.genai.types")
    fake_types.EmbedContentConfig = FakeConfig
    fake_types.HttpOptions = FakeHttpOptions
    fake_types.Content = FakeContent
    fake_types.Part = FakePart
    fake_google.genai = fake_genai
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)

    monkeypatch.setattr(llm.settings, "openai_api_key", "")
    monkeypatch.setattr(llm.settings, "gemini_api_key", "test-key")
    monkeypatch.setattr(llm.settings, "embedding_model", "gemini-embedding-2")
    monkeypatch.setattr(llm.settings, "embedding_batch_size", 2)

    document_vectors = list(llm.embed_batches(
        ["chunk one", "chunk two"], task_type="RETRIEVAL_DOCUMENT"
    ))
    assert len(document_vectors[0]) == 2
    assert [item.parts[0].text for item in calls[0]["contents"]] == [
        "title: none | text: chunk one",
        "title: none | text: chunk two",
    ]
    assert calls[0]["config"].kwargs == {"output_dimensionality": 1536}

    query_vectors = llm.embed(["find a method"], task_type="RETRIEVAL_QUERY")
    assert len(query_vectors) == 1
    assert calls[1]["contents"][0].parts[0].text == (
        "task: search result | query: find a method"
    )
    assert calls[1]["config"].kwargs == {"output_dimensionality": 1536}


def test_embedding_profile_guard_rejects_unknown_or_different_vector_spaces():
    _import_pipeline_with_missing_package_stubs()
    from app.services.embedding_profile import (
        EmbeddingModelMismatchError,
        ensure_embedding_model_compatible,
    )
    from sqlalchemy.dialects import postgresql

    class FakeDB:
        def scalar(self, statement):
            self.statement = statement
            return "chunk-from-other-model"

    db = FakeDB()
    with pytest.raises(EmbeddingModelMismatchError, match="Delete and re-upload"):
        ensure_embedding_model_compatible(db, "gemini-embedding-2")

    sql = str(db.statement.compile(
        dialect=postgresql.dialect(),
        compile_kwargs={"literal_binds": True},
    ))
    assert "embedding_model" in sql
    assert "IS DISTINCT FROM" in sql


def test_embedding_profile_guard_allows_empty_or_consistent_index():
    _import_pipeline_with_missing_package_stubs()
    from app.services.embedding_profile import ensure_embedding_model_compatible

    class FakeDB:
        def scalar(self, statement):
            self.statement = statement
            return None

    ensure_embedding_model_compatible(FakeDB(), "text-embedding-3-small")


def test_upload_records_embedding_model_identity_on_each_chunk():
    source = (PROJECT_ROOT / "app/api/routes.py").read_text(encoding="utf-8")
    assert '"embedding_model": settings.embedding_model' in source
    assert '"embedding_dimension": settings.embedding_dimension' in source
    assert "ensure_embedding_model_compatible(db)" in source


def test_retrieval_only_pipeline_skips_all_chat_stages(monkeypatch):
    pipeline = _import_pipeline_with_missing_package_stubs()

    class DummyDB:
        pass

    candidate = {
        "id": "c1", "text": "The method uses hybrid retrieval.",
        "document_id": "d1", "parent_id": "p1", "page": 3,
        "page_start": 3, "page_end": 3, "section": "Methodology",
        "metadata": {"child_page_ranges": [[3, 0, 32]]},
        "rrf_rank": 1, "rrf_score": 0.02, "ranking_source": "rrf",
    }
    retrieval_calls = {}

    def fake_retrieve(*_args, **kwargs):
        retrieval_calls.update(kwargs)
        return [candidate], ["find the method"], {"multi_query": "disabled", "hyde": "disabled"}

    monkeypatch.setattr(pipeline, "retrieve_candidates", fake_retrieve)
    monkeypatch.setattr(pipeline, "rerank", lambda _q, rows, k: rows[:k])
    monkeypatch.setattr(pipeline, "_parent_expand", lambda _db, rows, document_ids=None: [
        {**rows[0], "parent_text": rows[0]["text"], "parent_page_start": 3,
         "parent_page_end": 3, "parent_section": "Methodology",
         "parent_metadata": {"parent_page_ranges": [[3, 0, 32]]}}
    ])
    monkeypatch.setattr(pipeline, "generate", lambda *_a, **_k: pytest.fail("chat generation must be skipped"))
    monkeypatch.setattr(pipeline, "compress", lambda *_a, **_k: pytest.fail("compression must be skipped"))
    monkeypatch.setattr(pipeline.settings, "enable_compression", True)
    monkeypatch.setattr(pipeline.settings, "enable_multi_query", True)
    monkeypatch.setattr(pipeline.settings, "enable_citation_audit", True)

    result = pipeline.answer_question(DummyDB(), "find the method", top_k=1, use_hyde=True, retrieval_only=True)

    assert retrieval_calls["use_hyde"] is False
    assert retrieval_calls["use_multi_query"] is False
    assert result["pipeline_status"]["answer_generation"] == "skipped_retrieval_only"
    assert result["sources"][0]["citation_id"] == "S1"
    assert result["sources"][0]["evidence_verified"] is True
    assert result["timings_ms"]["generation_ms"] == 0.0


def test_free_tier_mode_suppresses_optional_llm_calls(monkeypatch):
    pipeline = _import_pipeline_with_missing_package_stubs()

    class DummyDB:
        pass

    candidate = {
        "id": "c1", "text": "The study evaluates hybrid retrieval.",
        "document_id": "d1", "parent_id": "p1", "page": 2,
        "page_start": 2, "page_end": 2, "section": "Results",
        "metadata": {"child_page_ranges": [[2, 0, 38]]},
        "rrf_rank": 1, "rrf_score": 0.03, "ranking_source": "rrf",
    }
    retrieval_calls = {}
    chat_calls = []

    def fake_retrieve(*_args, **kwargs):
        retrieval_calls.update(kwargs)
        return [candidate], ["question"], {"multi_query": "disabled", "hyde": "disabled"}

    monkeypatch.setattr(pipeline, "retrieve_candidates", fake_retrieve)
    monkeypatch.setattr(pipeline, "rerank", lambda _q, rows, k: rows[:k])
    monkeypatch.setattr(pipeline, "_parent_expand", lambda _db, rows, document_ids=None: [
        {**rows[0], "parent_text": rows[0]["text"], "parent_page_start": 2,
         "parent_page_end": 2, "parent_section": "Results",
         "parent_metadata": {"parent_page_ranges": [[2, 0, 38]]}}
    ])
    monkeypatch.setattr(pipeline, "compress", lambda *_a, **_k: pytest.fail("compression must be suppressed"))
    monkeypatch.setattr(pipeline, "verify_citations", lambda *_a, **_k: pytest.fail("semantic audit must be suppressed"))

    def fake_generate(*_args, **_kwargs):
        chat_calls.append("answer")
        return "The study evaluates hybrid retrieval [S1]."

    monkeypatch.setattr(pipeline, "generate", fake_generate)
    monkeypatch.setattr(pipeline.settings, "gemini_free_tier_mode", True)
    monkeypatch.setattr(pipeline.settings, "enable_multi_query", True)
    monkeypatch.setattr(pipeline.settings, "enable_compression", True)
    monkeypatch.setattr(pipeline.settings, "enable_citation_audit", True)

    result = pipeline.answer_question(DummyDB(), "question", top_k=1, use_hyde=True)

    assert retrieval_calls["use_hyde"] is False
    assert retrieval_calls["use_multi_query"] is False
    assert chat_calls == ["answer"]
    assert result["pipeline_status"]["answer_generation"] == "completed"
    assert result["pipeline_status"]["multi_query"] == "suppressed_free_tier_mode"
    assert result["pipeline_status"]["hyde"] == "suppressed_free_tier_mode"
    assert result["pipeline_status"]["compression"]["status"] == "suppressed_free_tier_mode"
    assert result["pipeline_status"]["citation_audit"] == "suppressed_free_tier_mode"
    assert result["citation_verification"]["status"] == "deterministic_only"


def test_retrieval_only_reports_all_skipped_llm_stages_explicitly(monkeypatch):
    pipeline = _import_pipeline_with_missing_package_stubs()

    class DummyDB:
        pass

    monkeypatch.setattr(
        pipeline,
        "retrieve_candidates",
        lambda *args, **kwargs: ([], ["question"], {"multi_query": "disabled", "hyde": "disabled"}),
    )
    monkeypatch.setattr(pipeline.settings, "enable_multi_query", True)
    monkeypatch.setattr(pipeline.settings, "enable_compression", True)
    monkeypatch.setattr(pipeline.settings, "enable_citation_audit", True)
    monkeypatch.setattr(pipeline.settings, "gemini_free_tier_mode", False)

    result = pipeline.answer_question(DummyDB(), "question", retrieval_only=True)
    status = result["pipeline_status"]
    assert status["multi_query"] == "skipped_retrieval_only"
    assert status["hyde"] == "skipped_retrieval_only"
    assert status["answer_generation"] == "skipped_retrieval_only"
    assert status["citation_audit"] == "skipped_retrieval_only"
    assert status["compression"]["status"] == "skipped_retrieval_only"


def test_direct_retrieval_call_cannot_bypass_free_tier_chat_stage_suppression(monkeypatch):
    pipeline = _import_pipeline_with_missing_package_stubs()

    class DummyDB:
        pass

    monkeypatch.setattr(pipeline.settings, "gemini_free_tier_mode", True)
    monkeypatch.setattr(pipeline, "ensure_embedding_model_compatible", lambda _db: None)
    monkeypatch.setattr(pipeline, "rewrite_queries", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("multi-query must be suppressed")))
    monkeypatch.setattr(pipeline, "hyde_query", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("HyDE must be suppressed")))
    monkeypatch.setattr(pipeline, "embed", lambda texts: [[0.1] * 1536 for _ in texts])
    monkeypatch.setattr(pipeline, "vector_search", lambda *_args, **_kwargs: [])

    _candidates, queries, status = pipeline.retrieve_candidates(
        DummyDB(),
        "original question",
        use_hyde=True,
        use_multi_query=True,
        use_bm25=False,
        use_vector=True,
    )
    assert queries == ["original question"]
    assert status["multi_query"] == "suppressed_free_tier_mode"
    assert status["hyde"] == "suppressed_free_tier_mode"


def test_query_blocks_legacy_placeholder_index_before_gemini_generation(monkeypatch):
    pipeline = _import_pipeline_with_missing_package_stubs()

    template = (
        "Detailed explanation of concept, examples, and purpose relevant to OOP interview, "
        "such as encapsulation, inheritance, abstraction, or polymorphism, providing clarity "
        "on how it works and its real-world importance. Each answer is roughly 80 words, "
        "summarizing key points concisely for quick revision during interviews."
    )
    candidates = []
    expanded = []
    for number in range(42, 47):
        record = {
            "id": f"chunk-{number}", "text": f"Question {number} Answer for question {number}. {template}",
            "document_id": "doc-1", "parent_id": f"parent-{number}",
            "page": number // 10, "page_start": number // 10, "page_end": number // 10,
            "section": "75 OOPs Interview Questions & Answers", "metadata": {},
            "rrf_rank": number - 41, "rrf_score": 1 / number, "ranking_source": "rrf",
        }
        candidates.append(record)
        expanded.append({
            **record,
            "parent_text": record["text"],
            "parent_page_start": record["page_start"],
            "parent_page_end": record["page_end"],
            "parent_section": record["section"],
            "parent_metadata": {},
        })

    monkeypatch.setattr(
        pipeline,
        "retrieve_candidates",
        lambda *args, **kwargs: (candidates, ["OOP four pillars"], {"multi_query": "disabled", "hyde": "disabled"}),
    )
    monkeypatch.setattr(pipeline, "rerank", lambda _question, rows, _k: rows)
    monkeypatch.setattr(pipeline, "_parent_expand", lambda _db, _rows, document_ids=None: expanded)
    monkeypatch.setattr(
        pipeline, "generate",
        lambda *_args, **_kwargs: pytest.fail("Gemini generation must not run on placeholder evidence"),
    )
    monkeypatch.setattr(pipeline.settings, "gemini_free_tier_mode", True)
    monkeypatch.setattr(pipeline.settings, "enable_compression", False)
    monkeypatch.setattr(pipeline.settings, "enable_citation_audit", False)
    monkeypatch.setattr(pipeline.settings, "enable_multi_query", False)

    result = pipeline.answer_question(object(), "Explain the four pillars of OOP", top_k=5)

    assert result["sources"] == []
    assert result["pipeline_status"]["source_quality_guard"] == "blocked_unreliable_placeholder_content"
    assert result["pipeline_status"]["answer_generation"] == "skipped_source_quality"
    assert "placeholder/template text" in result["answer"]
