from __future__ import annotations

import hashlib
import hmac

from app.core.security import (
    UPLOAD_PATH, api_token_matches, requires_api_token, upload_origin_allowed,
    upload_token_matches,
)
from app.db.session import normalize_database_url


def make_upload_token(secret: str, expires_at: int) -> str:
    message = f"research-rag-upload:POST:{UPLOAD_PATH}:{expires_at}".encode()
    signature = hmac.new(secret.encode(), message, hashlib.sha256).hexdigest()
    return f"{expires_at}.{signature}"


def test_render_postgres_url_uses_installed_psycopg_v3_driver():
    assert normalize_database_url("postgresql://user:pass@host/db") == (
        "postgresql+psycopg://user:pass@host/db"
    )
    assert normalize_database_url("postgres://user:pass@host/db") == (
        "postgresql+psycopg://user:pass@host/db"
    )


def test_api_token_comparison_rejects_missing_or_wrong_tokens():
    assert api_token_matches("secret", "secret")
    assert not api_token_matches("secret", None)
    assert not api_token_matches("secret", "wrong")


def test_upload_token_is_valid_only_inside_short_expiry_window():
    secret = "a" * 48
    token = make_upload_token(secret, 1120)
    assert upload_token_matches(secret, token, now=1000)
    assert not upload_token_matches(secret, token, now=1120)
    assert not upload_token_matches(secret, token, now=800)
    assert not upload_token_matches("b" * 48, token, now=1000)


def test_upload_token_rejects_tampering_and_unbounded_expiry():
    secret = "a" * 48
    token = make_upload_token(secret, 1400)
    assert not upload_token_matches(secret, token, now=1000)
    assert not upload_token_matches(secret, token[:-1] + "0", now=1000)
    assert not upload_token_matches(secret, "not-a-token", now=1000)


def test_upload_token_signature_is_bound_to_upload_route_and_method():
    secret = "a" * 48
    other_message = f"research-rag-upload:DELETE:{UPLOAD_PATH}:1120".encode()
    bad_signature = hmac.new(secret.encode(), other_message, hashlib.sha256).hexdigest()
    assert not upload_token_matches(secret, f"1120.{bad_signature}", now=1000)


def test_api_token_path_matching_protects_documents_and_queries_only():
    assert requires_api_token("/documents")
    assert requires_api_token("/documents/upload")
    assert requires_api_token("/query")
    assert not requires_api_token("/ready")
    assert not requires_api_token("/health")


def test_direct_upload_requires_exact_allowed_web_origin():
    allowed = ["https://research-rag.vercel.app"]
    assert upload_origin_allowed("https://research-rag.vercel.app", allowed)
    assert upload_origin_allowed("https://research-rag.vercel.app/", allowed)
    assert not upload_origin_allowed("https://attacker.example", allowed)
    assert not upload_origin_allowed(None, allowed)
