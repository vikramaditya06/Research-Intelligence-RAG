"""Regression tests for issues found during the deep reliability audit."""
from __future__ import annotations

import hashlib
import sys
from types import SimpleNamespace

import fitz
import pytest

from app.ingestion.chunker import chunk_pages
from app.ingestion.pdf import _metadata, extract_pdf
from app.retrieval.rrf import reciprocal_rank_fusion
from app.services.evaluation import (
    recall_at_k,
    hit_rate_at_k,
    ndcg_at_k,
)
from app.services.storage import _is_application_owned_pdf


def test_arxiv_identifier_extracts_all_four_year_digits():
    class Page:
        def get_text(self, _kind):
            return "arXiv:2501.01234v2\nA technical paper title"

    class Doc:
        metadata = {}

        def __len__(self):
            return 1

        def __getitem__(self, index):
            assert index == 0
            return Page()

    metadata = _metadata(Doc())
    assert metadata["year"] == 2025


def test_password_protected_pdf_is_rejected(tmp_path):
    path = tmp_path / "locked.pdf"
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "Encrypted content")
    document.save(
        path,
        encryption=fitz.PDF_ENCRYPT_AES_256,
        owner_pw="owner-password",
        user_pw="user-password",
    )
    document.close()

    with pytest.raises(ValueError, match="Password-protected PDFs are not supported"):
        extract_pdf(str(path))


def test_child_and_parent_chunks_respect_hard_limit_for_unbroken_tokens():
    long_token = "x" * 1200
    pages = [{"page": 1, "text": "METHODS\n" + long_token + " tail words after the token."}]
    parents, children = chunk_pages(
        pages,
        parent_size=180,
        child_size=60,
        overlap=10,
    )
    assert parents and children
    assert all(len(parent.text) <= 180 for parent in parents)
    assert all(len(child.text) <= 60 for child in children)
    assert any("tail words after the token" in child.text for child in children)


def test_page_ranges_report_multpage_child_chunks():
    pages = [
        {"page": 1, "text": "METHODS\n" + "First page evidence continues across the document. " * 5},
        {"page": 2, "text": "Second page evidence continues the same section. " * 5},
    ]
    parents, children = chunk_pages(pages, parent_size=1500, child_size=1200, overlap=0)
    assert parents and children
    assert any(child.page_start == 1 and child.page_end == 2 for child in children)


def test_rrf_matches_manual_reciprocal_rank_calculation():
    result = reciprocal_rank_fusion(
        [("a", 0.9, {"id": "a"}), ("b", 0.8, {"id": "b"})],
        [("b", 0.9, {"id": "b"}), ("a", 0.8, {"id": "a"})],
        k=60,
    )
    scores = {item_id: score for item_id, score, _payload in result}
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)


def test_rrf_counts_duplicate_candidate_once_per_input_ranking():
    result = reciprocal_rank_fusion(
        [("a", 1, {"id": "a"}), ("a", 1, {"id": "a"}), ("b", 1, {"id": "b"})],
        k=60,
    )
    scores = {item_id: score for item_id, score, _payload in result}
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["b"] == pytest.approx(1 / 63)


def test_rrf_rejects_non_positive_smoothing_constant():
    with pytest.raises(ValueError, match="greater than zero"):
        reciprocal_rank_fusion([], k=0)


@pytest.mark.parametrize("metric", [recall_at_k, hit_rate_at_k, ndcg_at_k])
def test_metrics_return_zero_for_non_positive_k(metric):
    assert metric(["relevant"], {"relevant"}, 0) == 0.0
    assert metric(["relevant"], {"relevant"}, -1) == 0.0


def test_storage_cleanup_only_recognizes_full_content_hash(tmp_path):
    content = b"user-owned report even though it has a hash-like-looking name"
    fake_name = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef_report.pdf"
    arbitrary = tmp_path / fake_name
    arbitrary.write_bytes(content)
    assert _is_application_owned_pdf(arbitrary) is False

    owned_content = b"PDF-like test content"
    owned_name = f"{hashlib.sha256(owned_content).hexdigest()}_paper.pdf"
    owned = tmp_path / owned_name
    owned.write_bytes(owned_content)
    assert _is_application_owned_pdf(owned) is True


def test_citation_audit_cannot_assign_uncited_ids_to_claims(monkeypatch):
    from app.services import citations

    fake_llm = SimpleNamespace(
        generate_json=lambda *_args, **_kwargs: {
            "claims": [
                {"claim": "The system reached 90% accuracy", "citations": ["S2"], "supported": True}
            ]
        }
    )
    monkeypatch.setitem(sys.modules, "app.services.llm", fake_llm)

    sources = [
        {"text": "Evidence one", "evidence": "Evidence one"},
        {"text": "Evidence two", "evidence": "Evidence two"},
    ]
    result = citations.verify_citations("The system reached 90% accuracy [S1].", sources)
    assert result["valid"] is False
    assert result["claim_citations_match_answer"] is False


def test_readiness_checks_full_schema_constraints_and_indexes():
    from pathlib import Path

    source = (Path(__file__).resolve().parents[1] / "app/api/routes.py").read_text(encoding="utf-8")
    assert "required_indexes" in source
    assert "ix_chunks_embedding_hnsw" in source
    assert "vector_cosine_ops" in source
    assert "required_foreign_keys" in source
    assert "confdeltype" in source
    assert "required_not_null" in source


def test_incremental_migration_aligns_orm_non_nullable_columns():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    migration = (root / "alembic/versions/0005_model_nullability.py").read_text(encoding="utf-8")
    assert 'revision = "0005_model_nullability"' in migration
    assert 'down_revision = "0004_page_coords"' in migration
    assert 'nullable=False' in migration


def test_ocr_limits_raster_pixels_and_sets_subprocess_timeout(monkeypatch):
    from app.core.config import settings
    from app.ingestion import pdf
    import types

    calls = {}

    class Pixmap:
        width = 30
        height = 30
        samples = bytes(width * height * 3)

    class Page:
        rect = SimpleNamespace(width=1000, height=1000)

        def get_pixmap(self, matrix, alpha):
            calls["matrix"] = matrix
            calls["alpha"] = alpha
            return Pixmap()

    fake_tesseract = types.SimpleNamespace(
        image_to_string=lambda image, timeout: calls.update(timeout=timeout) or "recognized"
    )
    monkeypatch.setitem(sys.modules, "pytesseract", fake_tesseract)
    monkeypatch.setattr(settings, "ocr_max_pixels", 1000)
    monkeypatch.setattr(settings, "ocr_timeout_seconds", 7)

    assert pdf._ocr_page(Page()) == "recognized"
    assert calls["alpha"] is False
    assert calls["timeout"] == 7
    assert calls["matrix"].a < 2


def test_ocr_rejects_raster_output_over_pixel_limit(monkeypatch):
    from app.core.config import settings
    from app.ingestion import pdf
    import types

    class OversizedPixmap:
        width = 40
        height = 40
        samples = bytes(width * height * 3)

    class Page:
        rect = SimpleNamespace(width=100, height=100)

        def get_pixmap(self, matrix, alpha):
            return OversizedPixmap()

    monkeypatch.setitem(
        sys.modules,
        "pytesseract",
        types.SimpleNamespace(image_to_string=lambda *_args, **_kwargs: "should not run"),
    )
    monkeypatch.setattr(settings, "ocr_max_pixels", 1000)

    with pytest.raises(ValueError, match="OCR raster exceeds"):
        pdf._ocr_page(Page())


def test_real_scanned_pdf_ocr_when_tesseract_is_available(tmp_path):
    import shutil
    from io import BytesIO
    from pathlib import Path
    from PIL import Image, ImageDraw, ImageFont

    if shutil.which("tesseract") is None:
        pytest.skip("Tesseract executable is not installed")

    font_candidates = [
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("/Library/Fonts/Arial.ttf"),
    ]
    font_path = next((candidate for candidate in font_candidates if candidate.exists()), None)
    if font_path is None:
        pytest.skip("No known system font is available for the scanned-PDF fixture")

    image = Image.new("RGB", (1400, 1800), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(str(font_path), 64)
    expected = "OCR TEST RESEARCH PAPER"
    draw.text((100, 220), expected, fill="black", font=font)
    draw.text((100, 430), "Methodology and Results", fill="black", font=font)
    draw.text((100, 640), "The proposed retrieval system improves", fill="black", font=font)

    stream = BytesIO()
    image.save(stream, format="PNG")
    path = tmp_path / "scanned.pdf"
    document = fitz.open()
    page = document.new_page(width=595, height=842)
    page.insert_image(page.rect, stream=stream.getvalue())
    document.save(path)
    document.close()

    pages, _metadata = extract_pdf(
        str(path), enable_ocr=True, ocr_min_chars=80, max_pages=1
    )
    assert pages[0]["ocr_used"] is True
    assert pages[0]["ocr_error"] is None
    assert expected in pages[0]["text"]


def _import_llm_with_openai_stub(monkeypatch):
    import importlib
    import sys
    import types

    try:
        import openai  # noqa: F401
    except ModuleNotFoundError:
        module = types.ModuleType("openai")

        class ProviderError(Exception):
            pass

        class OpenAI:
            def __init__(self, **_kwargs):
                pass

        module.OpenAI = OpenAI
        module.BadRequestError = ProviderError
        module.RateLimitError = ProviderError
        module.APIConnectionError = ProviderError
        module.APITimeoutError = ProviderError
        monkeypatch.setitem(sys.modules, "openai", module)

    sys.modules.pop("app.services.llm", None)
    return importlib.import_module("app.services.llm")


def test_daily_quota_exhaustion_fails_fast_without_retry(monkeypatch):
    llm = _import_llm_with_openai_stub(monkeypatch)

    calls = {"count": 0}

    def exhausted():
        calls["count"] += 1
        raise RuntimeError(
            "Quota exceeded for metric: generate_content_free_tier_requests; "
            "Generate content requests per day limit exceeded"
        )

    with pytest.raises(llm.ProviderQuotaExhausted, match="daily/project quota is exhausted"):
        llm._with_retry(exhausted, attempts=3)

    assert calls["count"] == 1


def test_llm_sdk_internal_retries_are_disabled(monkeypatch):
    llm = _import_llm_with_openai_stub(monkeypatch)
    from app.core.config import settings

    captured = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(llm, "OpenAI", FakeOpenAI)
    monkeypatch.setattr(settings, "openai_api_key", "test-key")
    monkeypatch.setattr(settings, "gemini_api_key", "")
    monkeypatch.setattr(settings, "openai_base_url", None)
    monkeypatch.setattr(settings, "llm_timeout_seconds", 37)

    llm.client()

    assert captured["max_retries"] == 0
    assert captured["timeout"] == 37


def test_free_tier_defaults_disable_extra_chat_stages():
    from app.core.config import Settings

    cfg = Settings(_env_file=None)
    assert cfg.enable_multi_query is False
    assert cfg.enable_compression is False
    assert cfg.enable_citation_audit is False
    assert cfg.gemini_free_tier_mode is True
    assert cfg.llm_timeout_seconds == 45
    assert cfg.llm_max_attempts == 2


def test_deterministic_citation_validation_does_not_call_llm():
    from app.services.citations import verify_citations_deterministic

    sources = [{"text": "OOP has four pillars.", "evidence": "OOP has four pillars."}]
    result = verify_citations_deterministic("OOP has four pillars [S1].", sources)

    assert result["valid"] is True
    assert result["status"] == "deterministic_only"
    assert result["semantic_audit"] == "not_run"
    assert result["support_rate"] is None


def test_query_schema_accepts_retrieval_only_mode():
    from app.api.schemas import QueryRequest

    request = QueryRequest(question="Find the methodology section", retrieval_only=True)
    assert request.retrieval_only is True


def test_storage_reconciliation_hash_helper_checks_staging_and_final_bytes(tmp_path):
    from app.services.storage import _file_matches_sha256

    payload = b"known PDF payload"
    expected = hashlib.sha256(payload).hexdigest()
    staging = tmp_path / f".{expected}_request_paper.pdf.uploading"
    staging.write_bytes(payload)
    assert _file_matches_sha256(staging, expected) is True
    staging.write_bytes(b"tampered payload")
    assert _file_matches_sha256(staging, expected) is False
    assert _file_matches_sha256(staging, "not-a-sha256") is False


def _run_storage_reconciliation(monkeypatch, tmp_path, content, *, final_content=None):
    import types
    from app.services import storage

    file_hash = hashlib.sha256(content).hexdigest()
    staging = tmp_path / f".{file_hash}_request_paper.pdf.uploading"
    final = tmp_path / f"{file_hash}_paper.pdf"
    staging.write_bytes(content)
    if final_content is not None:
        final.write_bytes(final_content)
    doc = SimpleNamespace(id="doc-1", file_hash=file_hash, filename="paper.pdf", path=str(staging))

    fake_models = types.ModuleType("app.db.models")
    fake_models.Document = type("Document", (), {"id": "id"})
    monkeypatch.setitem(sys.modules, "app.db.models", fake_models)
    monkeypatch.setattr(storage.settings, "data_dir", str(tmp_path))
    monkeypatch.setattr(storage, "select", lambda _model: "select-documents")

    class FakeUpdate:
        def where(self, *_args):
            return self

        def values(self, **kwargs):
            self.kwargs = kwargs
            return self

    monkeypatch.setattr(storage, "update", lambda _model: FakeUpdate())

    class FakeDB:
        def __init__(self):
            self.commits = 0
            self.rollbacks = 0
            self.executed = []

        def scalars(self, _statement):
            return SimpleNamespace(all=lambda: [doc])

        def execute(self, statement):
            self.executed.append(statement)

        def commit(self):
            self.commits += 1

        def rollback(self):
            self.rollbacks += 1

    db = FakeDB()
    result = storage.reconcile_document_storage(db)
    return result, doc, staging, final, db


def test_storage_reconciliation_refuses_corrupt_existing_destination(monkeypatch, tmp_path):
    payload = b"original pdf bytes"
    result, doc, staging, final, db = _run_storage_reconciliation(
        monkeypatch, tmp_path, payload, final_content=b"corrupt destination"
    )
    assert result["repaired"] == 0
    assert doc.path == str(staging)
    assert staging.read_bytes() == payload
    assert final.read_bytes() == b"corrupt destination"
    assert db.commits == 0


def test_storage_reconciliation_promotes_only_hash_verified_staging_file(monkeypatch, tmp_path):
    payload = b"original pdf bytes"
    result, doc, staging, final, db = _run_storage_reconciliation(
        monkeypatch, tmp_path, payload
    )
    assert result["repaired"] == 1
    assert doc.path == str(final)
    assert final.read_bytes() == payload
    assert not staging.exists()
    assert db.commits == 1
