from pathlib import Path
import hashlib
import re
import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from sqlalchemy import delete, select, text, update
from sqlalchemy.exc import IntegrityError
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.ingestion.pdf import extract_pdf
from app.ingestion.chunker import chunk_pages
from app.ingestion.quality import analyze_document_quality
from app.core.config import settings
from app.core.logging import logger
from app.api.schemas import QueryRequest
from app.services.embedding_profile import (
    EmbeddingModelMismatchError,
    ensure_embedding_model_compatible,
)


router = APIRouter()
DATA_DIR = Path(settings.data_dir)
DATA_DIR.mkdir(parents=True, exist_ok=True)


def _safe_pdf_filename(raw_filename: str | None) -> str:
    """Return a bounded, filesystem-safe PDF basename across Windows/Linux."""
    raw = str(raw_filename or "document.pdf").replace("\\", "/")
    basename = raw.rsplit("/", 1)[-1]
    basename = re.sub(r"[\x00-\x1f<>:\"/\\|?*]", "_", basename)
    basename = re.sub(r"\s+", " ", basename).strip()
    if not basename.lower().endswith(".pdf"):
        basename += ".pdf"
    stem = basename[:-4].strip(" .") or "document"
    return f"{stem[:160]}.pdf"


@router.get("/health")
def health():
    return {"status": "ok"}


@router.get("/ready")
def ready(db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
        vector_extension = db.execute(
            text(
                "SELECT extname FROM pg_extension "
                "WHERE extname = 'vector'"
            )
        ).scalar_one_or_none()

        if vector_extension != "vector":
            raise RuntimeError("pgvector extension is unavailable")

        required_columns = {
            "documents": {
                "id", "filename", "title", "path", "file_hash", "authors",
                "abstract", "year", "doi", "created_at",
            },
            "parent_chunks": {
                "id", "document_id", "page_start", "page_end", "section",
                "text", "metadata_json",
            },
            "chunks": {
                "id", "document_id", "parent_id", "page", "page_start",
                "page_end", "section", "text", "metadata_json", "embedding",
            },
        }

        for table, columns in required_columns.items():
            actual = set(
                db.execute(
                    text(
                        """
                        SELECT column_name
                        FROM information_schema.columns
                        WHERE table_schema = current_schema()
                          AND table_name = :table
                        """
                    ),
                    {"table": table},
                ).scalars().all()
            )

            missing = columns - actual

            if missing:
                raise RuntimeError(
                    f"Required schema columns missing from "
                    f"{table}: {sorted(missing)!r}"
                )

        vector_type = db.execute(
            text(
                """
                SELECT format_type(a.atttypid, a.atttypmod)
                FROM pg_attribute a
                JOIN pg_class c ON c.oid = a.attrelid
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE n.nspname = current_schema()
                  AND c.relname = 'chunks'
                  AND a.attname = 'embedding'
                  AND NOT a.attisdropped
                """
            )
        ).scalar_one_or_none()

        # The initial DDL in older builds allowed NULL for ORM-required fields.
        required_not_null = {
            ("documents", "id"), ("documents", "filename"),
            ("documents", "path"), ("documents", "file_hash"),
            ("documents", "created_at"),
            ("parent_chunks", "id"), ("parent_chunks", "document_id"),
            ("parent_chunks", "page_start"), ("parent_chunks", "page_end"),
            ("parent_chunks", "text"), ("parent_chunks", "metadata_json"),
            ("chunks", "id"), ("chunks", "document_id"),
            ("chunks", "parent_id"), ("chunks", "page"),
            ("chunks", "page_start"), ("chunks", "page_end"),
            ("chunks", "text"), ("chunks", "metadata_json"),
        }
        nullable_columns = db.execute(
            text(
                """
                SELECT table_name, column_name
                FROM information_schema.columns
                WHERE table_schema = current_schema()
                  AND is_nullable = 'YES'
                """
            )
        ).all()
        nullable_pairs = {(row[0], row[1]) for row in nullable_columns}
        incorrectly_nullable = required_not_null & nullable_pairs
        if incorrectly_nullable:
            raise RuntimeError(
                f"Required columns allow NULL: {sorted(incorrectly_nullable)!r}"
            )

        required_indexes = {
            "ix_documents_file_hash", "ix_documents_year", "ix_documents_created_at",
            "ix_parent_chunks_document_id", "ix_parent_chunks_section",
            "ix_chunks_document_id", "ix_chunks_parent_id", "ix_chunks_page",
            "ix_chunks_section", "ix_chunks_embedding_hnsw",
        }
        index_rows = db.execute(
            text("SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = current_schema()")
        ).all()
        index_definitions = {row[0]: row[1].lower() for row in index_rows}
        missing_indexes = required_indexes - set(index_definitions)
        if missing_indexes:
            raise RuntimeError(f"Required database indexes missing: {sorted(missing_indexes)!r}")
        embedding_index_definition = index_definitions["ix_chunks_embedding_hnsw"]
        if "using hnsw" not in embedding_index_definition:
            raise RuntimeError("chunks.embedding index is not an HNSW index")
        if "vector_cosine_ops" not in embedding_index_definition:
            raise RuntimeError(
                "chunks.embedding HNSW index does not use vector_cosine_ops required by cosine retrieval"
            )
        if "unique" not in index_definitions["ix_documents_file_hash"]:
            raise RuntimeError("documents.file_hash index is not unique")

        required_foreign_keys = {
            ("parent_chunks", "documents", "document_id"),
            ("chunks", "documents", "document_id"),
            ("chunks", "parent_chunks", "parent_id"),
        }
        fk_rows = db.execute(
            text(
                """
                SELECT source.relname, target.relname,
                       pg_get_constraintdef(constraint_row.oid),
                       constraint_row.confdeltype
                FROM pg_constraint AS constraint_row
                JOIN pg_class AS source ON source.oid = constraint_row.conrelid
                JOIN pg_class AS target ON target.oid = constraint_row.confrelid
                JOIN pg_namespace AS ns ON ns.oid = source.relnamespace
                WHERE constraint_row.contype = 'f'
                  AND ns.nspname = current_schema()
                """
            )
        ).all()
        actual_foreign_keys = set()
        for source_table, target_table, definition, delete_rule in fk_rows:
            definition_lower = definition.lower()
            source_column = "document_id" if "document_id" in definition_lower else (
                "parent_id" if "parent_id" in definition_lower else None
            )
            if source_column and delete_rule == "c":
                actual_foreign_keys.add((source_table, target_table, source_column))
        missing_foreign_keys = required_foreign_keys - actual_foreign_keys
        if missing_foreign_keys:
            raise RuntimeError(
                f"Required cascading foreign keys missing: {sorted(missing_foreign_keys)!r}"
            )

        if vector_type != f"vector({settings.embedding_dimension})":
            raise RuntimeError(
                f"chunks.embedding has type {vector_type!r}; "
                f"expected vector({settings.embedding_dimension})"
            )

        db_versions = set(
            db.scalars(
                text("SELECT version_num FROM alembic_version")
            ).all()
        )

        if not db_versions:
            raise RuntimeError(
                "Database has no recorded Alembic migration revision"
            )

        alembic_ini = Path(__file__).resolve().parents[2] / "alembic.ini"
        alembic_config = Config(str(alembic_ini))
        alembic_config.set_main_option(
            "script_location",
            str(alembic_ini.parent / "alembic"),
        )

        heads = set(
            ScriptDirectory.from_config(
                alembic_config
            ).get_heads()
        )

        if db_versions != heads:
            raise RuntimeError(
                f"Database schema revisions are {sorted(db_versions)!r}; "
                f"expected Alembic heads {sorted(heads)!r}"
            )

        return {
            "status": "ready",
            "migration": sorted(db_versions),
        }

    except Exception as exc:
        logger.warning(
            "Readiness check failed: %s",
            type(exc).__name__,
        )
        raise HTTPException(503, "Application database/schema is not ready") from exc


@router.post("/documents/upload")
def upload(
    file: UploadFile = File(...),
    force_ocr: bool = Form(False),
    db: Session = Depends(get_db),
):
    from app.db.models import Document, Chunk, ParentChunk
    from app.services.llm import (
        embed_batches,
        ProviderQuotaExhausted,
        ProviderTemporaryUnavailable,
    )
    from app.services.pipeline import invalidate_bm25

    try:
        ensure_embedding_model_compatible(db)
    except EmbeddingModelMismatchError as exc:
        raise HTTPException(409, str(exc)) from exc

    original_basename = str(file.filename or "").replace("\\", "/").rsplit("/", 1)[-1]

    if not original_basename.lower().endswith(".pdf"):
        raise HTTPException(
            400,
            "Only PDF files are supported",
        )

    filename = _safe_pdf_filename(file.filename)
    content = file.file.read(settings.max_upload_bytes + 1)

    if len(content) > settings.max_upload_bytes:
        raise HTTPException(
            413,
            f"PDF exceeds maximum size of "
            f"{settings.max_upload_bytes // (1024 * 1024)} MB",
        )

    file_hash = hashlib.sha256(content).hexdigest()

    existing = db.scalar(
        select(Document).where(
            Document.file_hash == file_hash
        )
    )

    if existing:
        return {
            "document_id": existing.id,
            "filename": existing.filename,
            "duplicate": True,
            "pages": 0,
            "parents": 0,
            "chunks": 0,
        }

    final_path = DATA_DIR / f"{file_hash}_{filename}"

    staging_path = (
        DATA_DIR
        / f".{file_hash}_{uuid.uuid4().hex}_{filename}.uploading"
    )

    path = staging_path

    try:
        staging_path.write_bytes(content)

        pages, pdf_meta = extract_pdf(
            str(path),
            enable_ocr=(settings.enable_ocr or force_ocr),
            ocr_min_chars=settings.ocr_min_chars,
            max_pages=settings.max_pages,
            force_ocr=force_ocr,
        )

        if not pages:
            raise HTTPException(
                422,
                "No extractable text was found in the PDF. "
                "Enable OCR for scanned PDFs.",
            )

        parents, chunks = chunk_pages(
            pages,
            settings.parent_size,
            settings.chunk_size,
            settings.chunk_overlap,
        )

        source_quality = analyze_document_quality(
            pages, [chunk.text for chunk in chunks]
        )
        if source_quality.get("warnings"):
            logger.warning(
                "PDF source-quality warnings for %s: %s",
                filename,
                source_quality["warnings"],
            )
        if not source_quality.get("indexable", True):
            raise HTTPException(
                422,
                detail={
                    "message": (
                        "This PDF appears to contain repeated placeholder answers rather than "
                        "substantive source content. It was not indexed, and no embedding quota was used. "
                        "Check the original PDF or replace it with a complete document."
                    ),
                    "source_quality": source_quality,
                },
            )

        if not chunks:
            raise HTTPException(
                422,
                "PDF produced no usable text chunks",
            )

        doc = Document(
            filename=filename,
            title=pdf_meta.get("title") or Path(filename).stem,
            path=str(path),
            file_hash=file_hash,
            authors=pdf_meta.get("authors"),
            year=pdf_meta.get("year"),
            abstract=pdf_meta.get("abstract"),
            doi=pdf_meta.get("doi"),
        )

        db.add(doc)

        try:
            db.flush()

        except IntegrityError:
            # Another request may have indexed the same SHA-256 concurrently.
            # Roll back this transaction, then return the committed winner.
            db.rollback()

            existing = db.scalar(select(Document).where(Document.file_hash == file_hash))

            if existing is not None:
                # If this request used a different filename, its temporary file
                # is not the committed winner and must not become an orphan.
                if path != Path(existing.path):
                    path.unlink(missing_ok=True)

                return {
                    "document_id": existing.id,
                    "filename": existing.filename,
                    "duplicate": True,
                    "pages": 0,
                    "parents": 0,
                    "chunks": 0,
                }

            raise

        for p in parents:
            db.add(
                ParentChunk(
                    id=p.id,
                    document_id=doc.id,
                    page_start=p.page_start,
                    page_end=p.page_end,
                    section=p.section,
                    text=p.text,
                    metadata_json=p.metadata,
                )
            )

        chunk_offset = 0

        for vector_batch in embed_batches((c.text for c in chunks), task_type="RETRIEVAL_DOCUMENT"):
            batch_chunks = chunks[
                chunk_offset:chunk_offset + len(vector_batch)
            ]

            if len(batch_chunks) != len(vector_batch):
                raise RuntimeError(
                    "Embedding count does not match chunk batch"
                )

            for c, vec in zip(batch_chunks, vector_batch):
                db.add(
                    Chunk(
                        document_id=doc.id,
                        parent_id=c.parent_id,
                        page=c.page,
                        page_start=c.page_start,
                        page_end=c.page_end,
                        section=c.section,
                        text=c.text,
                        metadata_json={
                            **(c.metadata or {}),
                            "embedding_model": settings.embedding_model,
                            "embedding_dimension": settings.embedding_dimension,
                            "source_quality_status": source_quality["status"],
                            "source_quality_warnings": source_quality["warnings"],
                        },
                        embedding=vec,
                    )
                )

            chunk_offset += len(vector_batch)

        if chunk_offset != len(chunks):
            raise RuntimeError(
                "Embedding count does not match chunk count"
            )

        db.commit()

        # The DB commit is the source of truth. Move the successfully indexed
        # staging file into its final location atomically. If the process dies
        # between these steps, the DB still points at the staging file and a
        # reconciliation job can safely finish the rename later.
        try:
            staging_path.replace(final_path)

            db.execute(
                update(Document)
                .where(Document.id == doc.id)
                .values(path=str(final_path))
            )

            db.commit()
            doc.path = str(final_path)

        except Exception:
            db.rollback()

            # Compensate when possible: if the rename succeeded but the DB
            # update did not, move the file back so the committed DB path
            # remains valid and reconciliation can retry safely later.
            if final_path.exists() and not staging_path.exists():
                try:
                    final_path.replace(staging_path)
                except OSError:
                    logger.exception(
                        "Could not restore staging file for document %s",
                        doc.id,
                    )

            logger.exception(
                "Document %s indexed but final storage rename is pending",
                doc.id,
            )

        invalidate_bm25()

        return {
            "document_id": doc.id,
            "filename": filename,
            "duplicate": False,
            "pages": len(pages),
            "parents": len(parents),
            "chunks": len(chunks),
            "source_quality": source_quality,
        }

    except HTTPException:
        db.rollback()
        staging_path.unlink(missing_ok=True)

        if final_path != staging_path:
            final_path.unlink(missing_ok=True)

        raise

    except ProviderQuotaExhausted as exc:
        db.rollback()
        staging_path.unlink(missing_ok=True)
        logger.warning("Embedding provider quota exhausted during PDF ingestion")
        raise HTTPException(429, str(exc)) from exc

    except ProviderTemporaryUnavailable as exc:
        db.rollback()
        staging_path.unlink(missing_ok=True)
        logger.warning("Embedding provider unavailable during PDF ingestion: %s", type(exc).__name__)
        raise HTTPException(503, str(exc)) from exc

    except ValueError as exc:
        db.rollback()
        staging_path.unlink(missing_ok=True)

        if final_path != staging_path:
            final_path.unlink(missing_ok=True)

        raise HTTPException(422, str(exc)) from exc

    except Exception as exc:
        db.rollback()
        staging_path.unlink(missing_ok=True)

        logger.exception(
            "Document indexing failed: %s",
            exc,
        )

        raise HTTPException(
            500,
            "Document indexing failed. Check server logs for details.",
        ) from exc


@router.get("/documents")
def documents(db: Session = Depends(get_db)):
    from app.db.models import Document

    docs = db.scalars(
        select(Document).order_by(
            Document.created_at.desc()
        )
    ).all()

    return [
        {
            "id": d.id,
            "filename": d.filename,
            "title": d.title,
            "authors": d.authors,
            "year": d.year,
            "doi": d.doi,
        }
        for d in docs
    ]


@router.get("/documents/{document_id}/quality")
def document_quality(
    document_id: str,
    compare_ocr: bool = Query(
        False,
        description="Run OCR on every page and compare it with the embedded PDF text layer.",
    ),
    db: Session = Depends(get_db),
):
    """Re-check the original PDF and indexed chunk duplication without an LLM call."""
    from app.db.models import Document, Chunk

    doc = db.get(Document, document_id)
    if doc is None:
        raise HTTPException(404, "Document not found")

    pdf_path = Path(doc.path)
    if not pdf_path.is_file():
        raise HTTPException(
            410,
            "The original PDF is missing from document storage; restore it before source-quality analysis.",
        )

    try:
        pages, metadata = extract_pdf(
            str(pdf_path),
            enable_ocr=(settings.enable_ocr or compare_ocr),
            ocr_min_chars=settings.ocr_min_chars,
            max_pages=settings.max_pages,
            force_ocr=compare_ocr,
        )
        indexed_chunks = db.scalars(
            select(Chunk.text).where(Chunk.document_id == document_id)
        ).all()
        report = analyze_document_quality(pages, indexed_chunks)
        native_pages = [
            {"page": page.get("page"), "text": page.get("native_text") or ""}
            for page in pages
        ]
        native_report = analyze_document_quality(native_pages, indexed_chunks)
        ocr_pages = [
            {
                "page": page.get("page"),
                "text": page.get("ocr_text") or "",
                "native_text": "",
                "ocr_text": page.get("ocr_text") or "",
                "text_source": "ocr",
                "ocr_attempted": page.get("ocr_attempted", False),
                "ocr_used": page.get("ocr_used", False),
                "ocr_error": page.get("ocr_error"),
            }
            for page in pages
        ]
        ocr_report = analyze_document_quality(ocr_pages) if compare_ocr else None
        proposed_parents, proposed_chunks = chunk_pages(
            pages,
            settings.parent_size,
            settings.chunk_size,
            settings.chunk_overlap,
        )
        proposed_report = analyze_document_quality(
            pages, [chunk.text for chunk in proposed_chunks]
        )
        question_answer_numbers = sorted({
            int((chunk.metadata or {}).get("question_number"))
            for chunk in proposed_chunks
            if (chunk.metadata or {}).get("chunking_strategy") == "question_answer"
            and (chunk.metadata or {}).get("question_number") is not None
        })
    except ValueError as exc:
        raise HTTPException(422, f"Could not inspect the source PDF: {exc}") from exc
    except Exception as exc:
        logger.exception("Source-quality analysis failed for document %s", document_id)
        raise HTTPException(500, "Source-quality analysis failed; check API logs.") from exc

    return {
        "document_id": doc.id,
        "filename": doc.filename,
        "title": doc.title,
        "metadata_extracted": {
            "year": metadata.get("year"),
            "doi": metadata.get("doi"),
            "authors_present": bool(metadata.get("authors")),
            "abstract_present": bool(metadata.get("abstract")),
        },
        "quality": report,
        "native_text_quality": native_report if compare_ocr else None,
        "ocr_comparison": ({
            "requested": True,
            "pages_with_ocr_text": sum(bool(page.get("ocr_text")) for page in pages),
            "pages_with_ocr_errors": sum(bool(page.get("ocr_error")) for page in pages),
            "native_quality": native_report,
            "ocr_quality": ocr_report,
            "sample_pages": [
                {
                    "page": page.get("page"),
                    "native_text": str(page.get("native_text") or "")[:700],
                    "ocr_text": str(page.get("ocr_text") or "")[:700],
                    "ocr_error": page.get("ocr_error"),
                }
                for page in pages[:5]
            ],
        } if compare_ocr else {"requested": False}),
        "proposed_rechunking_preview": {
            "parent_count": len(proposed_parents),
            "child_chunk_count": len(proposed_chunks),
            "question_answer_chunk_count": sum(
                1 for chunk in proposed_chunks
                if (chunk.metadata or {}).get("chunking_strategy") == "question_answer"
            ),
            "question_answer_question_count": len(question_answer_numbers),
            "question_answer_question_numbers": question_answer_numbers,
            "section_aware_chunk_count": sum(
                1 for chunk in proposed_chunks
                if (chunk.metadata or {}).get("chunking_strategy") == "section_aware"
            ),
            "quality": proposed_report,
            "sample_chunks": [
                {
                    "question_number": (chunk.metadata or {}).get("question_number"),
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    "chunking_strategy": (chunk.metadata or {}).get("chunking_strategy"),
                    "text": chunk.text[:700],
                }
                for chunk in proposed_chunks[:10]
            ],
        },
    }


@router.post("/documents/{document_id}/reindex")
def reindex_document(
    document_id: str,
    force_ocr: bool = Query(
        False,
        description="Force OCR instead of trusting the embedded PDF text layer.",
    ),
    db: Session = Depends(get_db),
):
    """Rebuild one document's chunks/embeddings atomically using current code.

    All PDF extraction and Gemini embedding work happens before database rows
    are replaced. If extraction, quota, or embedding validation fails, the
    existing indexed document remains intact.
    """
    from app.db.models import Document, Chunk, ParentChunk
    from app.services.llm import (
        embed_batches,
        ProviderQuotaExhausted,
        ProviderTemporaryUnavailable,
    )
    from app.services.pipeline import invalidate_bm25

    doc = db.get(Document, document_id)
    if doc is None:
        raise HTTPException(404, "Document not found")

    pdf_path = Path(doc.path)
    if not pdf_path.is_file():
        raise HTTPException(410, "The original PDF is missing; restore it before re-indexing.")

    try:
        # Other indexed documents must use the configured embedding space;
        # the selected document is excluded because this operation replaces
        # all of its old vectors before committing.
        ensure_embedding_model_compatible(db, exclude_document_id=document_id)
        pages, pdf_meta = extract_pdf(
            str(pdf_path),
            enable_ocr=(settings.enable_ocr or force_ocr),
            ocr_min_chars=settings.ocr_min_chars,
            max_pages=settings.max_pages,
            force_ocr=force_ocr,
        )
        if not pages or not any(str(page.get("text", "")).strip() for page in pages):
            raise HTTPException(
                422,
                "No usable PDF text was extracted. Enable OCR for scanned/image-only pages.",
            )

        parents, chunks = chunk_pages(
            pages,
            settings.parent_size,
            settings.chunk_size,
            settings.chunk_overlap,
        )
        if not chunks:
            raise HTTPException(422, "The PDF produced no usable chunks under the current chunking rules.")

        source_quality = analyze_document_quality(pages, [chunk.text for chunk in chunks])
        if not source_quality.get("indexable", True):
            raise HTTPException(
                422,
                detail={
                    "message": (
                        "Re-indexing was stopped because the source PDF contains repeated placeholder "
                        "answers. Your existing indexed data was left unchanged and no new embeddings "
                        "were requested. Replace or correct the PDF before re-indexing."
                    ),
                    "source_quality": source_quality,
                },
            )
        vectors = []
        for batch in embed_batches(
            (chunk.text for chunk in chunks), task_type="RETRIEVAL_DOCUMENT"
        ):
            vectors.extend(batch)
        if len(vectors) != len(chunks):
            raise RuntimeError(
                f"Re-index embedding count mismatch ({len(vectors)} != {len(chunks)})"
            )

        # Replace old records in a single DB transaction. New records have
        # fresh IDs, and the existing PDF path/document identity is preserved.
        db.execute(delete(Chunk).where(Chunk.document_id == document_id))
        db.execute(delete(ParentChunk).where(ParentChunk.document_id == document_id))
        for parent in parents:
            db.add(ParentChunk(
                id=parent.id,
                document_id=document_id,
                page_start=parent.page_start,
                page_end=parent.page_end,
                section=parent.section,
                text=parent.text,
                metadata_json=parent.metadata,
            ))
        for chunk, vector in zip(chunks, vectors):
            db.add(Chunk(
                document_id=document_id,
                parent_id=chunk.parent_id,
                page=chunk.page,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                section=chunk.section,
                text=chunk.text,
                metadata_json={
                    **(chunk.metadata or {}),
                    "embedding_model": settings.embedding_model,
                    "embedding_dimension": settings.embedding_dimension,
                    "source_quality_status": source_quality["status"],
                    "source_quality_warnings": source_quality["warnings"],
                },
                embedding=vector,
            ))
        db.commit()
        db.expire_all()
        invalidate_bm25()
        return {
            "document_id": document_id,
            "filename": doc.filename,
            "reindexed": True,
            "extraction_mode": "forced_ocr" if force_ocr else ("configured_ocr_fallback" if settings.enable_ocr else "embedded_text"),
            "pages": len(pages),
            "parents": len(parents),
            "chunks": len(chunks),
            "source_quality": source_quality,
        }

    except HTTPException:
        db.rollback()
        raise
    except ProviderQuotaExhausted as exc:
        db.rollback()
        raise HTTPException(429, str(exc)) from exc
    except ProviderTemporaryUnavailable as exc:
        db.rollback()
        raise HTTPException(503, str(exc)) from exc
    except EmbeddingModelMismatchError as exc:
        db.rollback()
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        db.rollback()
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        db.rollback()
        logger.exception("Re-indexing failed for document %s", document_id)
        raise HTTPException(500, "Re-indexing failed; the previous indexed rows were preserved.") from exc


@router.delete("/documents/{document_id}")
def delete_document(
    document_id: str,
    db: Session = Depends(get_db),
):
    from app.db.models import Document
    from app.services.pipeline import invalidate_bm25

    doc = db.get(Document, document_id)

    if not doc:
        raise HTTPException(
            404,
            "Document not found",
        )

    path = Path(doc.path)

    try:
        # The database is the source of truth. Commit the deletion, then clean storage.
        db.delete(doc)
        db.commit()

        invalidate_bm25()

        cleanup_pending = False

        try:
            path.unlink(missing_ok=True)
        except OSError:
            cleanup_pending = True
            logger.exception(
                "Document %s deleted from DB but file cleanup failed: %s",
                document_id,
                path,
            )

        return {
            "deleted": document_id,
            "cleanup_pending": cleanup_pending,
        }

    except Exception:
        db.rollback()
        raise HTTPException(
            500,
            "Document deletion failed. Check server logs for details.",
        )


@router.post("/query")
def query(
    req: QueryRequest,
    db: Session = Depends(get_db),
):
    if not req.question.strip():
        raise HTTPException(
            400,
            "question must not be blank",
        )

    from app.db.models import Document
    from app.services.pipeline import answer_question
    from app.services.llm import ProviderQuotaExhausted, ProviderTemporaryUnavailable

    if (
        req.year_from is not None
        and req.year_to is not None
        and req.year_from > req.year_to
    ):
        raise HTTPException(
            400,
            "year_from must be <= year_to",
        )

    if req.document_ids:
        found = set(
            db.scalars(
                select(Document.id).where(
                    Document.id.in_(req.document_ids)
                )
            ).all()
        )

        missing = sorted(
            set(req.document_ids) - found
        )

        if missing:
            raise HTTPException(
                400,
                f"Unknown document_ids: {missing}",
            )

    if req.year_from is not None or req.year_to is not None:
        stmt = select(Document.id)

        if req.year_from is not None:
            stmt = stmt.where(
                Document.year >= req.year_from
            )

        if req.year_to is not None:
            stmt = stmt.where(
                Document.year <= req.year_to
            )

        year_ids = set(
            db.scalars(stmt).all()
        )

        document_ids = sorted(
            year_ids
            if not req.document_ids
            else set(req.document_ids) & year_ids
        )

        if not document_ids:
            return {
                "answer": (
                    "No indexed documents match the "
                    "requested metadata filters."
                ),
                "sources": [],
                "citation_verification": {
                    "valid": False,
                    "reason": "no_matching_documents",
                },
                "queries": [],
                "timings_ms": {},
            }

    else:
        document_ids = req.document_ids or None

    try:
        return answer_question(
            db,
            req.question.strip(),
            document_ids,
            req.top_k,
            req.use_hyde,
            req.retrieval_only,
        )

    except ProviderQuotaExhausted as exc:
        logger.warning("AI provider quota exhausted during query")
        raise HTTPException(429, str(exc)) from exc

    except ProviderTemporaryUnavailable as exc:
        logger.warning("AI provider unavailable during query: %s", type(exc).__name__)
        raise HTTPException(503, str(exc)) from exc

    except EmbeddingModelMismatchError as exc:
        raise HTTPException(409, str(exc)) from exc

    except RuntimeError as exc:
        logger.exception(
            "Query dependency failure: %s",
            exc,
        )
        raise HTTPException(
            503,
            "Query dependencies are unavailable. Check server logs for details.",
        )

    except Exception as exc:
        logger.exception(
            "Query failed: %s",
            exc,
        )
        raise HTTPException(
            500,
            "Query failed. Check server logs for details.",
        ) from exc