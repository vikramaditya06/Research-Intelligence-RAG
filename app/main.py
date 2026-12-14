from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.core.logging import request_logger, logger
from app.db.session import SessionLocal, engine
from app.core.config import settings
from app.core.security import (
    UPLOAD_PATH, api_token_matches, requires_api_token, upload_origin_allowed,
    upload_token_matches,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Repair document storage references once the application starts."""
    if engine is None:
        logger.warning(
            "Skipping storage reconciliation because the database driver is unavailable"
        )
    else:
        from app.services.storage import reconcile_document_storage

        db = SessionLocal()
        try:
            result = reconcile_document_storage(db)
            if result["repaired"] or result["removed_orphans"]:
                logger.info("Storage reconciliation: %s", result)
        except Exception:
            logger.exception("Storage reconciliation could not complete")
        finally:
            db.close()
    yield


app = FastAPI(
    title="Research Intelligence RAG",
    version="1.0.0",
    lifespan=lifespan,
)
_allowed_origins = [
    origin.strip().rstrip("/")
    for origin in settings.web_origin.split(",")
    if origin.strip()
]
@app.middleware("http")
async def protect_data_endpoints(request: Request, call_next):
    """Protect document and query endpoints when deployed behind a public proxy.

    Local Docker development remains unchanged when API_ACCESS_TOKEN is empty.
    In production, most requests use the server-side API token. Large PDF uploads
    use a short-lived token scoped only to POST /documents/upload.
    """
    path = request.url.path
    expected = settings.api_access_token
    if requires_api_token(path):
        # A production deployment must never silently expose the API if its
        # server-to-server credential was omitted from the hosting dashboard.
        if settings.app_env.lower() == "production" and not expected:
            return JSONResponse(
                status_code=503,
                content={"detail": "API authentication is not configured."},
                headers={"Cache-Control": "no-store"},
            )

        supplied = request.headers.get("x-api-key")
        authorized = api_token_matches(expected, supplied)

        # Large PDF uploads go directly from the authenticated browser to
        # Render, avoiding Vercel Function request-body limits. The temporary
        # token is valid only for POST /documents/upload.
        if (
            not authorized
            and path == UPLOAD_PATH
            and request.method.upper() == "POST"
        ):
            authorized = (
                upload_origin_allowed(request.headers.get("origin"), _allowed_origins)
                and upload_token_matches(
                    settings.upload_token_secret,
                    request.headers.get("x-upload-token"),
                )
            )

        if expected and not authorized:
            return JSONResponse(
                status_code=401,
                content={"detail": "Unauthorized API request"},
                headers={"Cache-Control": "no-store"},
            )
    return await call_next(request)


app.middleware("http")(request_logger)

# The browser uses a narrowly scoped temporary token for direct PDF uploads.
# Configure WEB_ORIGIN to the exact production Vercel origin; do not use '*'.
_allowed_origins = [
    origin.strip().rstrip("/")
    for origin in settings.web_origin.split(",")
    if origin.strip()
]
if _allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_allowed_origins,
        allow_credentials=False,
        allow_methods=["POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-Upload-Token"],
        max_age=300,
    )

app.include_router(router)
