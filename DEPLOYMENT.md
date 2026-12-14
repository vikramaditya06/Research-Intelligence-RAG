# Publish Research Intelligence RAG (Vercel + Render)

This deployment keeps the existing FastAPI + pgvector RAG engine and adds a Next.js interface for Vercel. The current Streamlit interface remains available for local Docker development.

## Architecture

- **Vercel (`web/`)** hosts the password-gated Next.js research interface.
- **Render (`render.yaml`)** hosts the Docker FastAPI backend, managed PostgreSQL, and a persistent disk for uploaded PDFs and Hugging Face model files.
- **Gemini** remains `gemini-4-hydrogen` for chat and `gemini-embedding-2` for embeddings, dimension 1536. The Gemini key is stored only in Render.

Most browser requests go through authenticated Next.js routes. The Next.js server validates an HttpOnly session and supplies the server-only `API_ACCESS_TOKEN` to FastAPI. PDF upload is different: Vercel Functions have a 4.5 MB request-body limit on the standard path, so the authenticated Next.js server issues a two-minute upload-only HMAC token and the browser sends the PDF directly to Render. This avoids sending large PDFs through a Vercel Function. The long-lived API token and upload-token signing secret are never sent to the browser.

## 1. Deploy the backend on Render

1. Open <https://dashboard.render.com> and choose **New → Blueprint**.
2. Connect GitHub repository `vikramaditya06/Research-Intelligence-RAG`, branch `main`.
3. Render detects `render.yaml`. It defines the Docker API service, PostgreSQL database, and 1 GB persistent disk.
4. Enter `GEMINI_API_KEY` when prompted. Keep it as a secret. The Blueprint generates `API_ACCESS_TOKEN` and `UPLOAD_TOKEN_SECRET` automatically.
5. The API container runs Alembic migrations before starting Uvicorn on Render's `$PORT`. The first migration enables the PostgreSQL `vector` extension.
6. Wait for the API service to become Live. Open `https://<render-api-host>/ready`; it should return HTTP 200 and a ready status.
7. In the Render API service's Environment page, copy the generated values for `API_ACCESS_TOKEN` and `UPLOAD_TOKEN_SECRET` for Vercel setup. Never commit them to GitHub.

The Blueprint currently selects a Standard web service, Basic 256 MB Postgres, and a 1 GB persistent disk. These are **paid resources**. At the published rates at the time this guide was prepared, that is approximately $25/month for the web service + $6/month for Postgres + $0.25/month for the disk (about **$31.25/month before taxes and any usage extras**). The 1 GB disk is necessary for the current local-file upload design: Render filesystems are otherwise ephemeral, and its free Postgres expires after 30 days. Check the current pricing before creating the Blueprint.

## 2. Deploy the Next.js interface on Vercel

1. Open <https://vercel.com/new> and import `vikramaditya06/Research-Intelligence-RAG`.
2. Set **Root Directory** to `web`. Use the Next.js preset and the default `npm install` / `npm run build` commands.
3. Add these Environment Variables for Production:
   - `FASTAPI_URL` = the public Render API URL, without a trailing slash.
   - `API_ACCESS_TOKEN` = the generated Render API token.
   - `UPLOAD_TOKEN_SECRET` = the exact generated Render upload-token secret.
   - `APP_PASSWORD` = a long, unique password for your private workspace.
   - `SESSION_SECRET` = a cryptographically random value of at least 32 characters.
4. Deploy and note the production Vercel URL, for example `https://your-project.vercel.app`.

Generate a session secret in PowerShell if needed:

```powershell
$bytes = New-Object byte[] 32
[System.Security.Cryptography.RandomNumberGenerator]::Fill($bytes)
$sessionSecret = [Convert]::ToHexString($bytes).ToLowerInvariant()
$sessionSecret
```

## 3. Allow direct PDF uploads from your Vercel domain

After Vercel has assigned the final production domain:

1. Return to Render → API service → Environment.
2. Add `WEB_ORIGIN` with the exact Vercel origin, including `https://` and no trailing slash (for example `https://your-project.vercel.app`). Do not use `*`.
3. Save changes and redeploy the API service.

The API CORS policy allows only `POST` from this exact origin and only the `Content-Type` and `X-Upload-Token` headers. The upload token expires after two minutes and is accepted only for `POST /documents/upload`.

## 4. Smoke test

1. Open the Vercel URL and sign in using `APP_PASSWORD`.
2. Confirm the document list loads.
3. Upload a small non-sensitive PDF. This consumes Gemini Embedding 2 quota.
4. Run a retrieval-only query first. It should not call Gemini chat generation.
5. When the Hydrogen chat quota is available, disable retrieval-only and test answer generation and citations.
6. Confirm Render `/ready` returns HTTP 200.

## Security / operational notes

- This is a single-workspace password gate, not multi-user authentication or per-user document isolation. Use a unique password and do not share it publicly.
- FastAPI fails closed in production if `API_ACCESS_TOKEN` is missing. Health and readiness endpoints are public and expose no document content.
- The browser never receives `API_ACCESS_TOKEN` or `UPLOAD_TOKEN_SECRET`. The temporary upload token is narrowly scoped and short-lived.
- Keep `.env`, API keys, PDFs, database dumps, and model caches out of Git.
- Render's persistent disk is single-instance storage. Do not horizontally scale this API until file storage is migrated to shared object storage.
- Vercel Hobby Functions have a 300-second maximum duration with Fluid Compute; the API proxy is configured below that ceiling. Very large/slow re-indexing should eventually move to a background worker.
- The public UI is a new Next.js frontend. The existing Streamlit UI remains for local Docker use.
