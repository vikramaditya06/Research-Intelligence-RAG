# Research Intelligence RAG

A production-minded, multi-document research assistant for papers, technical PDFs, reports, documentation and whitepapers.

## Pipeline

```text
PDF
 -> PyMuPDF extraction (+ Tesseract OCR for scanned pages)
 -> deterministic source-integrity / placeholder-content gate
 -> document metadata + SHA-256 deduplication
 -> section-aware parent chunks
 -> page-aware child chunks
 -> embeddings
 -> PostgreSQL + pgvector HNSW
 -> query rewriting / multi-query
 -> optional HyDE (retrieval only)
 -> dense retrieval + BM25
 -> Reciprocal Rank Fusion
 -> cross-encoder reranking
 -> parent-context expansion
 -> exact-span contextual compression
 -> grounded answer + [S1] citations
 -> deterministic evidence-span validation
 -> optional LLM claim-level citation audit
 -> optional bounded citation-repair pass
```

## What was fixed

### 1. Exact child page ranges and Q&A boundaries
Child chunks now retain `page_start` and `page_end`. A chunk spanning pages 4–5 is no longer incorrectly reported as page 4. Parent expansion also preserves its true page range.

Numbered Q&A documents are segmented so each question stays with its own answer. When a PDF damages a question heading at a page boundary (for example, `Question &` followed by `Answer for question 8`), the parser can use the numbered answer label as a fallback boundary. The source-quality preview reports the distinct question numbers detected, making missing or merged question records visible before re-indexing.

### 2. Deterministic citation/evidence verification
The compression model is not trusted blindly. Its extracted evidence must be found verbatim in the retrieved source text (with whitespace-normalized matching as a fallback). Citation IDs are validated, and the semantic claim audit is run only after span validation.

### 3. OCR works in Docker and is resource-bounded
The API image installs the actual `tesseract-ocr` executable in addition to the Python `pytesseract` wrapper. OCR rasterization is capped by `OCR_MAX_PIXELS`, and each page OCR subprocess has an `OCR_TIMEOUT_SECONDS` limit so oversized pages or stalled OCR do not consume unbounded resources.

### 4. Configurable expensive stages
The free-tier-safe defaults disable optional LLM-heavy stages. Enable them only when you intend to spend additional Gemini chat requests. To run controlled experiments, adjust:

```env
ENABLE_MULTI_QUERY=false
ENABLE_COMPRESSION=false
ENABLE_CITATION_AUDIT=false
GEMINI_FREE_TIER_MODE=true
ENABLE_OCR=false
RETRIEVAL_CANDIDATE_K=24
```

### 5. Metadata filtering
The API supports `year_from` and `year_to` filters and document-ID filtering. Metadata includes title, authors, publication year only when explicitly supported by first-page publication cues or an arXiv identifier, abstract and DOI when discoverable.

### 7. Source-integrity protection
Repeated placeholder answers are detected before embeddings are requested. New upload/re-index operations reject these PDFs with a source-quality explanation and preserve existing indexed rows. Queries also inspect legacy retrieved parent passages; placeholder-filled evidence is withheld and Gemini answer generation is skipped. This prevents an apparently successful retrieval from presenting repeated filler as useful research evidence.

### 6. Better evaluation
The benchmark runner now reports:

- Precision@K
- Recall@K
- MRR
- Hit Rate@K
- nDCG@K

The benchmark runner can compare vector, BM25, hybrid/RRF and HyDE configurations on a fixed labelled corpus. It reports retrieval metrics only; answer-quality evaluation requires reference answers and a separate judge/evaluation protocol.

## Free-tier-conscious Gemini operation

The default configuration (`GEMINI_FREE_TIER_MODE=true`) keeps Gemini 4 Hydrogen as the answer model and Gemini Embedding 2 as the embedding model. `GEMINI_FREE_TIER_MODE=true` forces optional chat-heavy stages (multi-query, compression and semantic citation auditing) off even if older `.env` flags still say `true`. This limits a normal research question to one mandatory chat-generation request; query embedding still uses the embedding API. Deterministic citation-ID and evidence-span checks remain enabled.

For retrieval testing without a Hydrogen chat request, select **Retrieval-only test** in Streamlit. It runs embedding-based retrieval, BM25, RRF, reranking and parent expansion, then returns the evidence without generating an answer.

Set `GEMINI_FREE_TIER_MODE=false` only when you deliberately want to re-enable additional LLM stages and have enough quota. Daily provider quota exhaustion is detected and returned immediately as HTTP 429 without repeated retries. SDK-internal retries are disabled so they do not multiply the application retry policy. Configure `LLM_TIMEOUT_SECONDS` and `LLM_MAX_ATTEMPTS` to bound temporary outages.

## Important engineering boundaries

- BM25 is an in-process cache. It is suitable for a portfolio/small deployment; for very large corpora or multiple API workers, replace it with PostgreSQL full-text search or a dedicated search service.
- PDF extraction is text-first. Tables, figures and equations are not yet reconstructed as multimodal structured objects.
- Full multi-user authentication, RBAC, multi-tenancy, object storage, distributed rate limiting and OpenTelemetry are not implemented. The hosted Next.js interface adds a single-workspace password gate and a server-side API token; the local Streamlit interface remains intended for local use.
- Citation verification is deterministic for evidence spans and LLM-assisted for semantic claim support. The LLM audit is never the only check.

## Setup

### Local

```bash
cp .env.example .env
# OpenAI: set OPENAI_API_KEY.
# Gemini: set GEMINI_API_KEY, set LLM_MODEL to a Gemini chat model,
# and set EMBEDDING_MODEL=gemini-embedding-001 or gemini-embedding-2
# (both configured here for 1536 dimensions).
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Start PostgreSQL/pgvector
# Docker Desktop must be running
docker compose up -d db

# Initialize/migrate the database
python scripts/init_db.py

# API
uvicorn app.main:app --reload

# Frontend, in another terminal
streamlit run frontend/streamlit_app.py
```

### Windows PowerShell (local Python API + Docker database)

```powershell
Copy-Item .env.example .env
# Edit .env and set OPENAI_API_KEY, or GEMINI_API_KEY plus Gemini model names.
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

docker compose up -d db
python scripts/init_db.py
uvicorn app.main:app --reload
```

In a second PowerShell window:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run frontend/streamlit_app.py
```

### Docker (API + database + frontend)

Create `.env` from `.env.example` first and set a valid API key. Then run:

```bash
docker compose up --build
```

Open the Streamlit UI at `http://localhost:8501` and the API docs at `http://localhost:8000/docs`.

Compose publishes the database, API and frontend on `127.0.0.1` by default. This prevents accidental exposure to other devices on the network. To deliberately expose the stack, set `HOST_BIND_ADDRESS=0.0.0.0` in `.env` only when you have an appropriate firewall and access-control/reverse-proxy arrangement. Do not expose the unauthenticated local-development API directly to the public internet.

The API service reads the complete `.env` file. Docker-specific values such as the internal database hostname (`db`) and API URL (`api`) are overridden by `docker-compose.yml`. With `ENABLE_OCR=true`, the API image already contains the Tesseract executable.

The Cross-Encoder model is downloaded from Hugging Face on first use and cached in a Docker volume between container recreations. For an environment that cannot download that model, set `ENABLE_RERANKER=false`; the pipeline will continue using RRF ordering instead of failing. When OCR is enabled for a local (non-Docker) run, install the Tesseract executable separately and ensure it is on `PATH`.

## Migrations

Alembic contains incremental migrations for child page ranges, explicit parent/child page-range coordinate metadata, and ORM/database nullability alignment:

```bash
alembic upgrade head
```

`scripts/init_db.py` runs `alembic upgrade head`, so local and deployment environments use the same migration path. Do not use `Base.metadata.create_all()` for application schema management.

## API

### Upload

`POST /documents/upload`

Accepts PDF only, validates size/page count and PDF structure, computes SHA-256, extracts metadata, chunks, embeds and stores the document with a database transaction plus crash-recoverable staging. The multipart field `force_ocr=true` runs OCR on every page and uses OCR text when available; use it when the PDF's embedded text layer is long but inaccurate. It requires Tesseract and is slower than normal embedded-text extraction.

### Source integrity gate

Uploads and re-index operations inspect extracted text before requesting embeddings. Repeated answer-template phrases (for example, generic "Detailed explanation of concept" filler repeated under numbered questions) cause HTTP 422 and are not indexed. This avoids spending embedding quota on a PDF that does not contain meaningful evidence. The same deterministic check also runs on retrieved parent passages from older indexes; when legacy placeholder content is detected, the query returns no sources and skips Gemini answer generation. If the PDF's visible pages contain real answers but its embedded text layer is wrong, compare OCR with `?compare_ocr=true` and only then re-index using `?force_ocr=true`.

### Source inspection and re-indexing

- `GET /documents/{document_id}/quality` performs local PDF/chunk diagnostics without Gemini. Add `?compare_ocr=true` to OCR every page and compare the visible-page OCR with the embedded text layer.
- `POST /documents/{document_id}/reindex` rebuilds that document's parents, children and vectors. Add `?force_ocr=true` to use OCR text where available. Embedding generation uses the configured embedding provider and may consume Gemini Embedding 2 quota.
- Re-indexing creates all new vectors before replacing existing database rows in one transaction. If extraction/embedding fails, the old indexed chunks remain. New chunking code does not retroactively change already-indexed documents until they are re-indexed.
- `python scripts/inspect_pdf.py path/to/document.pdf` prints extraction quality and proposed chunks without a database or Gemini API call. Add `--force-ocr` to compare/choose OCR text locally.
- If the rendered PDF itself contains generic filler/placeholder answers, OCR cannot repair the source. Replace that PDF with a genuine source; re-chunking alone cannot create missing knowledge.

### Query

`POST /query`

Example:

```json
{
  "question": "Compare the limitations of the proposed approaches.",
  "document_ids": [],
  "top_k": 8,
  "use_hyde": false,
  "year_from": 2020,
  "year_to": 2026
}
```

### Response highlights

```text
answer
sources[]
  citation_id
  document_id
  page_start
  page_end
  section
  evidence
  evidence_verified
citation_verification
queries
 timings_ms
```

## Evaluation workflow

1. Index a fixed benchmark corpus.
2. Label relevant child chunk IDs.
3. Run `python scripts/evaluate.py`.
4. Compare configurations.
5. Record retrieval and answer-quality metrics.

Do not use placeholder labels to claim performance. The sample benchmark intentionally skips unlabelled examples.

## Suggested learning order

1. Understand PDF extraction and page-aware chunking.
2. Understand embeddings and pgvector.
3. Compare vector retrieval vs BM25.
4. Understand RRF mathematically and experimentally.
5. Study cross-encoder reranking.
6. Study parent-child retrieval.
7. Add query rewriting and HyDE one at a time.
8. Understand contextual compression and why exact-span validation is necessary.
9. Build a labelled evaluation set.
10. Run ablations and measure retrieval quality.
11. Add tracing/observability when moving toward deployment.

## Operational notes

- `/health` means the API process is alive; `/ready` verifies PostgreSQL, pgvector, required tables, and that the recorded Alembic revisions exactly match the migration graph heads (without hard-coding a revision).
- Embeddings are sent in bounded batches and their dimension is validated against the current fixed 1536-dimensional database schema; unsupported `EMBEDDING_DIMENSION` overrides fail fast. Gemini Embedding 001 uses the native `google-genai` SDK with 1536 output dimensions and `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` task types. Gemini Embedding 2 uses a separate Content object per chunk, requests 1536 dimensions, and applies Google's text-only retrieval prefixes. No vector is silently truncated or padded.
- Each new child chunk records its embedding model and dimension in metadata. Query and upload operations fail with HTTP 409 when stored vectors use a different or unknown embedding model. Embedding spaces from different model families are not interchangeable; delete and re-upload the indexed documents after changing `EMBEDDING_MODEL`.
- Uploads are limited by both byte size and page count.
- BM25 is rebuilt only after document ingestion/deletion in a given API process; it remains process-local and is therefore not a distributed search index.
- Child chunks are ranked, then expanded to their parent context. The original child text is retained as `retrieval_text` for traceability. Repeated answer bodies are suppressed across explicitly labelled answers and clearly numbered question records (including records without an `Answer:` label), while retaining the highest-ranked evidence source.
- Numbered Q&A splitting recognizes explicit `Question 42` / `Q42` markers and common line-start forms such as `42. What is ...?` or `43) Explain ...`; line boundaries from PDF extraction are retained so these records can be detected.
- Query embeddings are cached in-process for one hour (up to 256 distinct queries, keyed by embedding model and dimension). Repeating the same question can therefore avoid another query-embedding API request. The cache is local to each API process and clears when the process restarts.
- Source-quality diagnostics report repeated boilerplate, repeated sentences, question markers, OCR errors/blank pages, exact duplicate chunks and question-number-normalized duplicate chunks. OCR comparison reports native-text and OCR character counts in separate fields.
- Exact evidence validation is deterministic; semantic citation auditing is LLM-assisted and is not treated as a mathematical guarantee.


## Reliability and readiness behavior

- `/ready` verifies PostgreSQL, pgvector, the required application tables, a populated `alembic_version` row, and that the HNSW embedding index uses `vector_cosine_ops` (the operator class used by cosine-distance retrieval).
- PDF validation and extraction happen in one extraction pass; the page-count limit is checked before page text/OCR work. Password-protected PDFs are rejected explicitly. OCR raster size and subprocess duration are bounded by `OCR_MAX_PIXELS` and `OCR_TIMEOUT_SECONDS`.
- Uploads are first written to a unique hidden `.uploading` staging file. After the indexing transaction commits, the file is atomically renamed to final storage. Startup reconciliation verifies the staging or existing destination file bytes against the document's full SHA-256 before repairing a crash between DB commit and rename. It removes orphan staging files, and only removes orphan final PDFs when the full 64-character SHA-256 filename prefix matches the file contents. Existing older 16-character-prefix PDFs are left untouched unless referenced by the database; this favors preserving user files over aggressive cleanup.
- Multi-query and HyDE are optional retrieval enhancements. If either generation step fails, retrieval falls back to the original query instead of failing the entire request.
- Cross-encoder reranking falls back to RRF ordering when the reranker is unavailable; source records retain `rrf_rank`, `rrf_score`, `rerank_score` (when available), and `ranking_source`.
- Compression falls back to full retrieved text and reports a structured `pipeline_status.compression` object with `configured`, `used`, and `status`; each source also reports `source_representation`.
- Citation verification reports explicit `passed`, `failed`, `unavailable`, or `disabled` status.
- Embeddings are batched and retried using one reusable API client per operation. When only `GEMINI_API_KEY` is configured and the embedding model is a Gemini Embedding model, embedding requests use the native Gemini SDK so dimensionality is requested from the provider. The OpenAI-compatible Gemini endpoint is used for chat generation; `OPENAI_BASE_URL` can override it. Retry behavior is limited to transient rate-limit, connection, timeout, and server failures; permanent request/authentication errors are not retried.


## Testing

Install the project dependencies in a clean virtual environment, then run:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pytest -q
```

GitHub Actions runs the same dependency installation and test command on pushes and pull requests. The local test suite includes mocked provider tests; a passing test suite does not replace a live Docker/PostgreSQL/Gemini end-to-end run or a labelled retrieval benchmark.


## Public deployment

The repository includes a Next.js frontend under `web/` for Vercel and a Render Blueprint (`render.yaml`) for the Docker FastAPI + pgvector backend. See [DEPLOYMENT.md](DEPLOYMENT.md) before creating cloud resources.
