# Repair, hardening and validation report

This report applies to the uploaded `Research-Intelligence-RAG-main(1).zip` source, repaired in a separate working copy. The original uploaded archive was not modified. No `.env` file or API credential was present in the source package or included in the repaired deliverable.

## Project architecture reviewed

- **API:** FastAPI routes for health/readiness, PDF upload, document listing/deletion and research queries; Pydantic request validation; SQLAlchemy sessions and ORM models.
- **Frontend:** Streamlit PDF upload, document listing/selection/deletion, publication-year filtering, HyDE toggle, answer, citation audit, retrieved evidence, pipeline status, query transformations and timing display.
- **Persistence:** PostgreSQL with pgvector, SQLAlchemy models, HNSW cosine index, cascading document/parent/child relationships, and Alembic migrations.
- **Ingestion:** PDF validation and PyMuPDF extraction, optional Tesseract OCR, metadata extraction, SHA-256 deduplication, section-aware parent/child chunking, page-range coordinates and batched embeddings.
- **Retrieval and answer generation:** Dense vector retrieval, BM25, RRF, optional Cross-Encoder, parent-context expansion, multi-query rewriting, optional HyDE, evidence compression, grounded LLM generation, deterministic citation/evidence checks, LLM claim audit and one bounded verified repair.
- **Evaluation and operations:** Retrieval metrics, labelled-benchmark runner, Docker Compose, health/readiness endpoints, storage reconciliation and CI tests.

## Important fixes and hardening applied

### Retrieval, indexing and ranking

- Corrected empty document-filter semantics: `None` means unfiltered; an explicit empty list means no documents. BM25 now discards zero/non-finite scores so absent query terms do not introduce unrelated lexical candidates into RRF.
- Added generation-based BM25 cache invalidation and an in-process lock around rebuild/search so requests cannot pair stale rows with a rebuilt score array.
- Preserved the documented process-local BM25 limitation; multi-process workers do not share the cache.
- Hardened RRF input handling, duplicate IDs within a ranking, smoothing validation and deterministic ordering.
- Kept Cross-Encoder loading optional/lazy and ensured its unavailable/disabled path uses RRF ordering without labelling RRF values as Cross-Encoder scores.
- Made query-rewrite failures visible to the orchestration layer and retained safe original-query fallback; filters malformed, empty and duplicate rewrites.
- Filtered empty/duplicate HyDE text and retained the rule that hypothetical text is retrieval-only, never evidence.

### PDF, chunking and citations

- Rejects encrypted/password-protected PDFs explicitly.
- Checks page-count limits before iterating pages or invoking OCR.
- Added OCR raster pixel ceilings and a per-page Tesseract timeout to bound memory and execution time.
- Hard-splits unbroken long tokens so configured parent and child chunk size limits remain strict.
- Preserves child and parent page-range coordinates, including child chunks spanning multiple PDF pages.
- Corrected arXiv YYMM identifier publication-year extraction (for example, `arXiv:2501...` maps to 2025).
- Strengthened claim-audit consistency: the auditor's cited source IDs must agree with the citations actually used in the answer.
- Kept citation repair bounded and only accepts a replacement answer if it independently passes verification.
- Evaluation metrics return zero for non-positive K; Precision@K retains K as the denominator when fewer than K results are returned.

### Embeddings and LLM provider handling

- Removed silent truncation/padding of embeddings. Every vector is checked for exact count, exact configured dimension, finite values and non-zero magnitude.
- Uses the native Google GenAI SDK for Gemini embedding models when only a Gemini key is configured. Gemini Embedding 001 requests the configured 1536 dimensions and distinct document/query task types. Gemini Embedding 2 wraps each item in its own Content object (avoiding aggregate-vector behavior), requests 1536 dimensions, and adds the documented asymmetric search/document prefixes.
- Records embedding model and dimension in each newly stored child chunk. The query pipeline and upload endpoint fail closed with HTTP 409 when an existing vector index contains embeddings from another or unknown model; changing embedding models requires deleting and re-uploading indexed documents. Legacy chunks without model markers are treated as unknown rather than assumed to match the current environment.
- Keeps OpenAI-compatible provider embedding responses in input order and validates response indexes.
- Added bounded retry handling for transient rate-limit, connection, timeout and server errors, including status-coded native Gemini API errors. Permanent request/authentication errors fail without retry.
- The Gemini-compatible chat endpoint is selected only when Gemini is the configured provider and can be overridden with `OPENAI_BASE_URL`.

### API, storage, database and frontend

- Improved API readiness checks for required tables/columns, non-null constraints, pgvector dimension, required indexes/HNSW method, cascading foreign keys and current Alembic graph heads.
- Added migration `0005_model_nullability` to backfill legacy null metadata/timestamps and align DB constraints with required ORM fields.
- Keeps Alembic as the schema-management path; no `Base.metadata.create_all()` replacement was introduced.
- Added explicit 503 behavior when the PostgreSQL driver is unavailable.
- Uses SHA-256 content-addressed final filenames, unique staging names, transaction-aware commit/rename recovery and startup reconciliation.
- Orphan final-file cleanup now requires a complete 64-character SHA-256 name prefix that matches the file content; arbitrary user PDFs are not deleted based on a short hex-looking prefix.
- Fixed Streamlit selection to use stable document IDs rather than unhashable dictionary values and hardened document-list/delete network error handling.
- Docker Compose passes documented settings, waits for healthy database/API services, and persists PostgreSQL, document and Hugging Face cache volumes.

## Validation performed in this environment

| Validation | Status | Actual result |
|---|---|---|
| Python compilation | PASS | `python -m compileall -q app frontend scripts tests alembic` |
| Unit/regression tests | PASS | `pytest -q`: **94 passed, 0 skipped** |
| API smoke tests | PASS (mocked/test client) | Health and OpenAPI routes exercised; readiness correctly returns unavailable when DB is absent |
| PDF extraction | PASS (local fixture PDFs) | Text PDF extraction, bad/corrupt input and page-limit behavior tested |
| Encrypted PDF rejection | PASS | Password-protected fixture rejected with explicit validation error |
| Chunking/page citations | PASS | Hard token limits and multi-page child range cases tested |
| BM25/RRF/metrics | PASS | Empty filters, cache locking semantics, manually calculated RRF examples and metric edge cases tested |
| Pipeline orchestration | PASS (mocked provider/data stages) | Answer pipeline exercised with mocked retrieval/rerank/parent expansion/generation |
| Gemini embedding adapters | PASS (mocked SDK) | Embedding 001 task types; Embedding 2 per-item Content objects/prefixes; output dimensions and mismatch rejection tested |
| Provider retry behavior | PASS (mocked errors) | Transient 503 retried; permanent 400/401 not retried |
| OCR | PASS (real local Tesseract) | Generated scanned-image PDF was OCRed; expected text recovered; pixel ceiling and timeout contracts also tested |
| Streamlit contract | PASS (mocked Streamlit/HTTP) | Document ID selection and labels tested; frontend network flows exercised through mocks |
| Docker Compose structure | PASS (static YAML parse and contract tests) | Services, dependencies, volumes, Tesseract and environment mapping inspected |
| Alembic migration generation | PASS (offline SQL compilation) | Migration chain compiled to SQL, including migration 0005 |

## Checks blocked by this execution environment

The following checks were **not performed** and are not claimed as passing:

- Live PostgreSQL/pgvector connection, schema migration execution, HNSW index inspection or data-level cascade tests.
- Actual provider API requests, embedding storage and hosted-model answer generation. No API key was supplied and package installation could not reach the package index. Gemini 001/2 request construction and response validation were tested with mocked SDK objects, not live provider credentials.
- Docker image builds or running `docker compose up`; the Docker executable/daemon is unavailable here.
- A real running Streamlit browser session against a live API/database.
- A quality benchmark with labelled relevant chunk IDs. The checked-in sample evaluation dataset is empty, so no precision/recall/MRR/nDCG performance claims are made.

## Exact local setup

1. Extract the ZIP and open the project root in PowerShell.
2. Copy and edit the environment file:

   ```powershell
   Copy-Item .env.example .env
   notepad .env
   ```

3. Set one provider. For OpenAI, supply `OPENAI_API_KEY`. For Gemini, supply `GEMINI_API_KEY`, set `LLM_MODEL` to an available Gemini chat model, and choose `EMBEDDING_MODEL=gemini-embedding-001` or `gemini-embedding-2`. The current PostgreSQL vector schema requires `EMBEDDING_DIMENSION=1536`. Existing legacy chunks without embedding-model metadata must be removed and re-uploaded before using this hardened build; the application will not guess which model created those vectors.
4. Start Docker Desktop, then install Python 3.11 and dependencies if running the API/frontend outside Docker:

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

5. Start all services with Docker:

   ```powershell
   docker compose up --build
   ```

   Or start only the database with `docker compose up -d db`, then run `alembic upgrade head`, `uvicorn app.main:app --reload`, and `streamlit run frontend/streamlit_app.py` in separate terminals.

6. Open Streamlit at `http://localhost:8501` and API docs at `http://localhost:8000/docs`. Check `/health` for process liveness and `/ready` for database/schema readiness.

## Final assessment

**Functionally working with known limitations.** The source compiles and all 94 available regression tests pass, including mocked API/frontend/pipeline/provider contracts and a real local scanned-PDF OCR smoke test. This is not classified as fully end-to-end validated because live PostgreSQL/pgvector, Docker and authenticated model-provider calls could not be run in this environment. No real retrieval-quality scores are claimed without a labelled benchmark.

## Free-tier operation and quota-related reliability update

This update was made after the live Docker logs showed repeated Gemini OpenAI-compatible chat `503` responses followed by a `429 RESOURCE_EXHAUSTED` response stating that the `generate_content_free_tier_requests` daily limit for `gemini-4-hydrogen` had been reached.

### Changes

1. **Daily quota fail-fast handling**
   - Added `ProviderQuotaExhausted` detection for explicit per-day/project quota messages.
   - A daily quota error is not retried because short retries cannot restore a daily quota.
   - The API returns HTTP 429 with a safe, actionable message.

2. **Bounded provider retries and timeouts**
   - Disabled OpenAI SDK-internal retries (`max_retries=0`) so they do not multiply the application's retry loop.
   - Added configurable `LLM_TIMEOUT_SECONDS` (default 45) and `LLM_MAX_ATTEMPTS` (default 2).
   - Temporary provider failures use a bounded retry policy and then return a clear HTTP 503.
   - Daily quota exhaustion is returned immediately.

3. **Free-tier-conscious defaults**
   - Defaults for multi-query rewriting, contextual compression and LLM claim-level citation auditing are now disabled.
   - Added `GEMINI_FREE_TIER_MODE=true`, which suppresses these optional stages even when an older `.env` still has their individual flags set to `true`.
   - Gemini 4 Hydrogen remains the chat model in `.env.example` and Docker Compose defaults.
   - Gemini Embedding 2 remains the embedding model with the existing 1536-dimensional schema.
   - With HyDE unchecked and the optional chat stages disabled, a normal answer request makes one mandatory chat-generation call. Query embeddings still use the embedding endpoint.

4. **Deterministic citation checks when semantic auditing is disabled**
   - Citation IDs and evidence-span integrity are checked locally without another model request.
   - The response explicitly labels this as `deterministic_only`; it does not claim semantic claim-level support was audited.

5. **Retrieval-only test mode**
   - Added `retrieval_only` to the API query schema and pipeline.
   - Streamlit exposes a retrieval-only checkbox that skips HyDE, multi-query rewriting, compression, answer generation and LLM citation auditing.
   - It still performs query embedding, vector retrieval, BM25, RRF, local Cross-Encoder reranking and parent expansion. The embedding endpoint is still used; no Hydrogen chat request is made.

6. **Frontend timeout and quota feedback**
   - Query HTTP timeout is bounded to a 5-second connect / 120-second read timeout.
   - Streamlit displays a clear message when the API returns HTTP 429 for daily quota exhaustion.

### Verification

- `python -m compileall -q app frontend scripts`: passed.
- `python -m pytest -q`: **103 passed**.
- Tests cover quota fail-fast behavior, disabled SDK retries, free-tier defaults, deterministic citation checks, the retrieval-only schema and pipeline, and frontend request wiring.

### Deployment note

The current user's existing `.env` is outside this archive and must be edited separately. Keep `LLM_MODEL=gemini-4-hydrogen`, `EMBEDDING_MODEL=gemini-embedding-2`, and `EMBEDDING_DIMENSION=1536`. Set `GEMINI_FREE_TIER_MODE=true`, `ENABLE_MULTI_QUERY=false`, `ENABLE_COMPRESSION=false`, `ENABLE_CITATION_AUDIT=false`, `LLM_TIMEOUT_SECONDS=45`, and `LLM_MAX_ATTEMPTS=2`. Keep the HyDE checkbox unchecked for ordinary questions. No database volume or uploaded document needs to be deleted or recreated.

The package does not remove or reset Google's daily quota and does not bypass provider limits. A Hydrogen answer still requires the provider quota to be available. Retrieval-only mode can test retrieval while chat generation is unavailable, subject to the separate embedding quota.
