from pathlib import Path
import hashlib

from sqlalchemy import select, update

from app.core.logging import logger
from app.core.config import settings


def _file_matches_sha256(path: Path, expected_hash: str) -> bool:
    """Compare a file's full SHA-256 with a known content hash."""
    expected = str(expected_hash or "").lower()
    if len(expected) != 64 or any(ch not in "0123456789abcdef" for ch in expected):
        return False
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    except OSError:
        return False
    return digest.hexdigest() == expected


def _is_application_owned_pdf(path: Path) -> bool:
    """Recognize only full-SHA256 content-addressed PDFs we create.

    The filename prefix alone is insufficient: a user's own PDF could happen
    to start with hexadecimal characters. Verifying the complete content hash
    avoids treating unrelated files as disposable application orphans.
    """
    prefix, separator, _name = path.name.partition("_")
    return bool(separator and _file_matches_sha256(path, prefix))


def reconcile_document_storage(db) -> dict[str, int]:
    """Repair DB/file mismatches left by crashes around the atomic rename.

    A committed document may temporarily point at a hidden .uploading file.
    On startup, finish that rename when possible. Orphan staging files that
    have no corresponding committed document are removed.
    """
    from app.db.models import Document

    data_dir = Path(settings.data_dir)
    repaired = 0
    removed_orphans = 0
    missing_references = 0
    docs = db.scalars(select(Document)).all()
    # Normalize paths so absolute/relative DB values compare consistently with
    # files discovered under the application-owned data directory.
    by_path = {Path(d.path).resolve(): d for d in docs}

    for doc in docs:
        current = Path(doc.path)
        if not current.name.startswith(f".{doc.file_hash}_") or not current.name.endswith(".uploading"):
            continue
        final_path = data_dir / f"{doc.file_hash}_{doc.filename}"
        try:
            if final_path.exists():
                # A previous attempt may have written the destination but
                # crashed before updating the DB. Only trust it when its full
                # content hash matches the document's content-addressed name.
                if not _file_matches_sha256(final_path, doc.file_hash):
                    logger.error(
                        "Refusing to reconcile document %s: destination exists but its SHA-256 does not match document hash",
                        doc.id,
                    )
                    continue
                current.unlink(missing_ok=True)
            else:
                # The staging file's name was derived from the upload hash,
                # but verify its bytes before promoting it after a crash.
                if not _file_matches_sha256(current, doc.file_hash):
                    logger.error(
                        "Refusing to promote staging file for document %s: SHA-256 does not match document hash",
                        doc.id,
                    )
                    continue
                current.replace(final_path)
            db.execute(update(Document).where(Document.id == doc.id).values(path=str(final_path)))
            db.commit()
            doc.path = str(final_path)
            # Keep the in-memory reference map in sync so the repaired final
            # file is not mistaken for an orphan later in this same pass.
            by_path.pop(current.resolve(), None)
            by_path[final_path.resolve()] = doc
            repaired += 1
        except Exception:
            db.rollback()
            logger.exception("Storage reconciliation failed for document %s", doc.id)

    # Detect committed DB rows whose referenced file disappeared.  Do not
    # delete the document automatically: its chunks/metadata may still be
    # valuable, and an operator can restore the file and retry.
    for doc in docs:
        current = Path(doc.path)
        if not current.exists():
            missing_references += 1
            logger.error("Document %s references missing storage file %s", doc.id, current)

    for staging in data_dir.iterdir():
        if not staging.is_file() or not staging.name.endswith(".uploading"):
            continue
        if staging.resolve() not in by_path:
            try:
                staging.unlink(missing_ok=True)
                removed_orphans += 1
            except OSError:
                logger.exception("Could not remove orphan staging file %s", staging)

    # A document deletion is intentionally committed before filesystem cleanup.
    # If the process crashes or unlink() fails, the final PDF can survive after
    # its DB row is gone. Since this directory is owned by the application, any
    # non-staging PDF that is not referenced by a committed Document is safe to
    # treat as an orphan and remove during startup reconciliation.
    for pdf in data_dir.iterdir():
        if not pdf.is_file() or pdf.suffix.lower() != ".pdf":
            continue
        # Only delete content-addressed PDFs whose complete SHA-256 matches
        # the filename. Arbitrary user-managed PDFs are never inferred to be
        # application-owned based on a short hexadecimal prefix alone.
        if pdf.resolve() in by_path or not _is_application_owned_pdf(pdf):
            continue
        try:
            pdf.unlink(missing_ok=True)
            removed_orphans += 1
            logger.warning("Removed orphan document file %s", pdf)
        except OSError:
            logger.exception("Could not remove orphan document file %s", pdf)

    return {"repaired": repaired, "removed_orphans": removed_orphans, "missing_references": missing_references}
