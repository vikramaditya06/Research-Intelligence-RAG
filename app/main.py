from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.core.logging import request_logger, logger
from app.db.session import SessionLocal, engine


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
app.middleware("http")(request_logger)
app.include_router(router)
