"""Security helpers for private API access and short-lived direct PDF uploads."""
from __future__ import annotations

import hashlib
import hmac
import secrets
import time

PROTECTED_API_PATHS = ("/documents", "/query")
UPLOAD_PATH = "/documents/upload"
UPLOAD_TOKEN_TTL_MAX_SECONDS = 300


def requires_api_token(path: str) -> bool:
    """Return True for data-bearing endpoints, leaving health checks public."""
    return any(path == prefix or path.startswith(prefix + "/") for prefix in PROTECTED_API_PATHS)


def api_token_matches(expected: str, supplied: str | None) -> bool:
    """Constant-time comparison for a configured service-to-service token."""
    if not expected or supplied is None:
        return False
    return secrets.compare_digest(expected, supplied)


def upload_origin_allowed(origin: str | None, allowed_origins: list[str]) -> bool:
    """Require the exact configured browser origin for direct PDF uploads."""
    if not origin:
        return False
    normalized = origin.strip().rstrip("/")
    return bool(normalized) and any(
        normalized == configured.strip().rstrip("/")
        for configured in allowed_origins
        if configured.strip()
    )


def upload_token_matches(
    secret: str, supplied: str | None, *, now: int | None = None
) -> bool:
    """Validate a short-lived HMAC token scoped only to POST /documents/upload.

    The token is minted by the authenticated Next.js server. It is deliberately
    not a general API credential and expires within five minutes.
    """
    if not secret or not supplied:
        return False
    try:
        expires_text, supplied_signature = supplied.split(".", 1)
        if not expires_text.isdigit() or len(supplied_signature) != 64:
            return False
        expires_at = int(expires_text)
        current = int(time.time()) if now is None else int(now)
        if expires_at <= current or expires_at > current + UPLOAD_TOKEN_TTL_MAX_SECONDS:
            return False
        message = f"research-rag-upload:POST:{UPLOAD_PATH}:{expires_at}".encode("utf-8")
        expected = hmac.new(secret.encode("utf-8"), message, hashlib.sha256).hexdigest()
        return secrets.compare_digest(expected, supplied_signature)
    except (ValueError, TypeError):
        return False
