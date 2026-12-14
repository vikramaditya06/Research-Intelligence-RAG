"""Fast local smoke tests that do not need PostgreSQL or external API keys."""

import fitz
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.ingestion.pdf import extract_pdf


def _write_pdf(path, page_count=1):
    doc = fitz.open()
    for index in range(page_count):
        page = doc.new_page()
        page.insert_text((72, 72), f"INTRODUCTION\nThis is sample research text on page {index + 1}.")
    doc.save(path)
    doc.close()


def test_api_health_endpoint_is_available_without_database():
    from app.main import app

    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_pdf_extraction_returns_page_text_and_metadata(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    _write_pdf(pdf_path)

    pages, metadata = extract_pdf(str(pdf_path), max_pages=2)

    assert len(pages) == 1
    assert pages[0]["page"] == 1
    assert "sample research text" in pages[0]["text"]
    assert isinstance(metadata, dict)


def test_pdf_page_limit_is_enforced(tmp_path):
    pdf_path = tmp_path / "two-pages.pdf"
    _write_pdf(pdf_path, page_count=2)

    with pytest.raises(ValueError, match="maximum allowed is 1"):
        extract_pdf(str(pdf_path), max_pages=1)


def test_pdf_header_validation_is_enforced(tmp_path):
    path = tmp_path / "not-a-pdf.pdf"
    path.write_text("not a pdf", encoding="utf-8")

    with pytest.raises(ValueError, match="not a valid PDF"):
        extract_pdf(str(path))


def test_settings_reject_invalid_chunk_configuration():
    with pytest.raises(ValueError, match="CHUNK_OVERLAP"):
        Settings(chunk_size=100, chunk_overlap=100)

    with pytest.raises(ValueError, match="PARENT_SIZE"):
        Settings(chunk_size=100, chunk_overlap=10, parent_size=99)


def test_settings_reject_non_positive_retrieval_limits():
    with pytest.raises(ValueError, match="greater than zero"):
        Settings(top_k_vector=0)


def test_gemini_key_is_accepted_as_provider_key():
    configured = Settings(openai_api_key="", gemini_api_key="gemini-test-key")
    assert configured.api_key == "gemini-test-key"


def test_settings_reject_non_positive_default_top_k():
    with pytest.raises(ValueError, match="greater than zero"):
        Settings(default_top_k=0)



def test_ready_returns_503_when_database_dependencies_or_service_are_unavailable():
    from app.main import app

    with TestClient(app) as client:
        response = client.get("/ready")
    assert response.status_code == 503


def test_openapi_exposes_expected_api_routes():
    from app.main import app

    with TestClient(app) as client:
        schema = client.get("/openapi.json").json()
    paths = set(schema["paths"])
    assert {
        "/health",
        "/ready",
        "/documents/upload",
        "/documents",
        "/documents/{document_id}",
        "/documents/{document_id}/quality",
        "/documents/{document_id}/reindex",
        "/query",
    } <= paths



def test_openapi_exposes_ocr_diagnostic_and_reindex_controls():
    from app.main import app

    with TestClient(app) as client:
        schema = client.get("/openapi.json").json()

    upload_schema = schema["components"]["schemas"]["Body_upload_documents_upload_post"]
    assert "force_ocr" in upload_schema["properties"]
    quality_parameters = schema["paths"]["/documents/{document_id}/quality"]["get"]["parameters"]
    reindex_parameters = schema["paths"]["/documents/{document_id}/reindex"]["post"]["parameters"]
    assert any(item["name"] == "compare_ocr" for item in quality_parameters)
    assert any(item["name"] == "force_ocr" for item in reindex_parameters)
