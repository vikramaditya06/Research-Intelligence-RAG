"""Inspect PDF text extraction and proposed RAG chunks without any API calls.

Example:
    python scripts/inspect_pdf.py path/to/document.pdf
    python scripts/inspect_pdf.py path/to/document.pdf --force-ocr --show-chunks 12
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow direct invocation as `python scripts/inspect_pdf.py ...` from any cwd.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import settings
from app.ingestion.chunker import chunk_pages
from app.ingestion.pdf import extract_pdf
from app.ingestion.quality import analyze_document_quality


def inspect_pdf(
    path: str | Path,
    *,
    force_ocr: bool = False,
    max_pages: int | None = None,
    show_chunks: int = 8,
) -> dict:
    pdf_path = Path(path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages, metadata = extract_pdf(
        str(pdf_path),
        enable_ocr=(settings.enable_ocr or force_ocr),
        ocr_min_chars=settings.ocr_min_chars,
        max_pages=max_pages if max_pages is not None else settings.max_pages,
        force_ocr=force_ocr,
    )
    parents, chunks = chunk_pages(
        pages,
        parent_size=settings.parent_size,
        child_size=settings.chunk_size,
        overlap=settings.chunk_overlap,
    )
    quality = analyze_document_quality(pages, [chunk.text for chunk in chunks])

    native_pages = [
        {"page": page.get("page"), "text": page.get("native_text") or ""}
        for page in pages
    ]
    native_quality = analyze_document_quality(native_pages)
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
    ocr_quality = analyze_document_quality(ocr_pages) if force_ocr else None

    return {
        "file": pdf_path.name,
        "extraction_mode": "forced_ocr" if force_ocr else "embedded_text_with_optional_fallback",
        "metadata": metadata,
        "quality": quality,
        "native_text_quality": native_quality,
        "ocr_quality": ocr_quality,
        "parent_count": len(parents),
        "child_chunk_count": len(chunks),
        "question_answer_chunk_count": sum(
            chunk.metadata.get("chunking_strategy") == "question_answer" for chunk in chunks
        ),
        "sample_chunks": [
            {
                "question_number": chunk.metadata.get("question_number"),
                "page_start": chunk.page_start,
                "page_end": chunk.page_end,
                "strategy": chunk.metadata.get("chunking_strategy"),
                "text": chunk.text[:700],
            }
            for chunk in chunks[:max(0, show_chunks)]
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, help="Path to the source PDF")
    parser.add_argument(
        "--force-ocr",
        action="store_true",
        help="OCR every page and use OCR text where available, even if the embedded text layer is long.",
    )
    parser.add_argument("--max-pages", type=int, default=None)
    parser.add_argument("--show-chunks", type=int, default=8)
    args = parser.parse_args()

    try:
        result = inspect_pdf(
            args.pdf,
            force_ocr=args.force_ocr,
            max_pages=args.max_pages,
            show_chunks=args.show_chunks,
        )
    except Exception as exc:
        parser.exit(2, f"PDF inspection failed: {type(exc).__name__}: {exc}\n")

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
