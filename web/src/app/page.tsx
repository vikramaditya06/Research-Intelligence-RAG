"use client";

import { FormEvent, useCallback, useEffect, useMemo, useState } from "react";

type DocumentItem = {
  id: string;
  filename: string;
  title?: string | null;
  year?: number | null;
  authors?: string[] | null;
  created_at?: string | null;
};
type SourceItem = {
  document_id?: string;
  filename?: string;
  title?: string;
  page?: number;
  page_start?: number;
  page_end?: number;
  section?: string;
  text?: string;
  rerank_score?: number;
  dense_score?: number;
  bm25_score?: number;
};
type ApiResult = Record<string, any>;

async function parseResponse(response: Response): Promise<any> {
  const text = await response.text();
  let payload: any = text;
  try { payload = text ? JSON.parse(text) : {}; } catch { /* leave plain text */ }
  if (!response.ok) {
    const detail = payload?.detail;
    const message = typeof detail === "string" ? detail : detail?.message || payload?.error || response.statusText;
    throw new Error(message || `Request failed (${response.status})`);
  }
  return payload;
}

async function api(path: string, init?: RequestInit) {
  const response = await fetch(`/api/backend/${path.replace(/^\//, "")}`, { ...init, cache: "no-store" });
  return parseResponse(response);
}

function Login({ onLogin }: { onLogin: () => void }) {
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setBusy(true); setError("");
    try {
      const response = await fetch("/api/auth/login", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ password }),
      });
      const result = await parseResponse(response);
      if (result.authenticated) onLogin();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Login failed.");
    } finally { setBusy(false); }
  }

  return <main className="login-shell">
    <div className="login-card">
      <div className="brand-mark">RI</div>
      <p className="eyebrow">RESEARCH WORKSPACE</p>
      <h1>Research Intelligence <span>RAG</span></h1>
      <p className="muted">Search your documents, inspect evidence, and generate answers grounded in your sources.</p>
      <form onSubmit={submit} className="login-form">
        <label htmlFor="app-password">Workspace password</label>
        <input id="app-password" type="password" autoComplete="current-password" value={password} onChange={(e) => setPassword(e.target.value)} required placeholder="Enter your access password" />
        {error && <div className="alert error">{error}</div>}
        <button className="primary full" disabled={busy || !password}>{busy ? "Signing in…" : "Open workspace"}</button>
      </form>
      <p className="fine-print">Private workspace · Your API credentials stay server-side</p>
    </div>
  </main>;
}

export default function Home() {
  const [authenticated, setAuthenticated] = useState<boolean | null>(null);
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [question, setQuestion] = useState("");
  const [retrievalOnly, setRetrievalOnly] = useState(false);
  const [useHyde, setUseHyde] = useState(false);
  const [yearFrom, setYearFrom] = useState("1900");
  const [yearTo, setYearTo] = useState("2100");
  const [topK, setTopK] = useState("8");
  const [answer, setAnswer] = useState<ApiResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [busyMessage, setBusyMessage] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [forceOcr, setForceOcr] = useState(false);
  const [qualityId, setQualityId] = useState("");
  const [compareOcr, setCompareOcr] = useState(false);
  const [qualityResult, setQualityResult] = useState<ApiResult | null>(null);

  const refreshDocuments = useCallback(async () => {
    const data = await api("documents");
    const list = Array.isArray(data) ? data : [];
    setDocuments(list);
    setSelectedIds((previous) => previous.filter((id) => list.some((d: DocumentItem) => d.id === id)));
    setQualityId((previous) => previous && list.some((d: DocumentItem) => d.id === previous) ? previous : (list[0]?.id || ""));
  }, []);

  useEffect(() => {
    let active = true;
    fetch("/api/auth/session", { cache: "no-store" }).then(parseResponse).then((r) => {
      if (!active) return;
      setAuthenticated(Boolean(r.authenticated));
      if (r.authenticated) refreshDocuments().catch((e) => setError(e.message));
    }).catch(() => { if (active) setAuthenticated(false); });
    return () => { active = false; };
  }, [refreshDocuments]);

  const selectedNames = useMemo(() => documents.filter((d) => selectedIds.includes(d.id)).map((d) => d.filename), [documents, selectedIds]);

  async function logout() {
    await fetch("/api/auth/logout", { method: "POST" });
    setAuthenticated(false); setDocuments([]); setAnswer(null);
  }

  async function uploadDocument(event: FormEvent) {
    event.preventDefault();
    if (!uploadFile) return;
    setBusy(true); setBusyMessage("Extracting PDF and creating embeddings…"); setError(""); setNotice(""); setQualityResult(null);
    try {
      // Get a 2-minute, upload-only token from our authenticated Next.js server.
      // The PDF then travels directly to Render, bypassing Vercel's function
      // request-body size limit. The long-lived API token never reaches the browser.
      const tokenResponse = await fetch("/api/upload-token", { method: "POST", cache: "no-store" });
      const uploadAuth = await parseResponse(tokenResponse);
      const form = new FormData();
      form.append("file", uploadFile);
      form.append("force_ocr", String(forceOcr));
      const uploadResponse = await fetch(uploadAuth.uploadUrl, {
        method: "POST",
        headers: { "X-Upload-Token": uploadAuth.token },
        body: form,
        cache: "no-store",
      });
      const result = await parseResponse(uploadResponse);
      setNotice(`Indexed ${result.filename || uploadFile.name}: ${result.chunks ?? "?"} chunks created.`);
      setUploadFile(null);
      const input = document.getElementById("pdf-upload") as HTMLInputElement | null;
      if (input) input.value = "";
      await refreshDocuments();
    } catch (e) { setError(e instanceof Error ? e.message : "Upload failed."); }
    finally { setBusy(false); setBusyMessage(""); }
  }

  async function runQuery(event: FormEvent) {
    event.preventDefault();
    if (question.trim().length < 3) return;
    setBusy(true); setBusyMessage(retrievalOnly ? "Retrieving evidence…" : "Retrieving evidence and generating an answer…");
    setError(""); setNotice(""); setAnswer(null);
    try {
      const payload = {
        question: question.trim(),
        document_ids: selectedIds,
        top_k: Number(topK),
        use_hyde: useHyde,
        retrieval_only: retrievalOnly,
        year_from: Number(yearFrom),
        year_to: Number(yearTo),
      };
      const result = await api("query", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
      setAnswer(result);
    } catch (e) { setError(e instanceof Error ? e.message : "Query failed."); }
    finally { setBusy(false); setBusyMessage(""); }
  }

  async function deleteDocument(doc: DocumentItem) {
    if (!window.confirm(`Delete ${doc.filename} and its indexed chunks?`)) return;
    setBusy(true); setError(""); setNotice("");
    try {
      await api(`documents/${encodeURIComponent(doc.id)}`, { method: "DELETE" });
      setNotice(`${doc.filename} deleted.`); setQualityResult(null); await refreshDocuments();
    } catch (e) { setError(e instanceof Error ? e.message : "Delete failed."); }
    finally { setBusy(false); }
  }

  async function inspectQuality() {
    if (!qualityId) return;
    setBusy(true); setBusyMessage("Inspecting embedded text and source quality…"); setError(""); setQualityResult(null);
    try {
      const q = new URLSearchParams({ compare_ocr: String(compareOcr) });
      setQualityResult(await api(`documents/${encodeURIComponent(qualityId)}/quality?${q.toString()}`));
    } catch (e) { setError(e instanceof Error ? e.message : "Quality inspection failed."); }
    finally { setBusy(false); setBusyMessage(""); }
  }

  async function reindexDocument() {
    if (!qualityId || !window.confirm("Re-indexing consumes Gemini Embedding 2 quota. Continue?")) return;
    setBusy(true); setBusyMessage("Re-indexing document…"); setError(""); setNotice("");
    try {
      const q = new URLSearchParams({ force_ocr: String(forceOcr) });
      const result = await api(`documents/${encodeURIComponent(qualityId)}/reindex?${q.toString()}`, { method: "POST" });
      setNotice(`Re-indexed ${result.filename}: ${result.chunks} chunks.`);
      setQualityResult(null); await refreshDocuments();
    } catch (e) { setError(e instanceof Error ? e.message : "Re-index failed."); }
    finally { setBusy(false); setBusyMessage(""); }
  }

  if (authenticated === null) return <main className="loading-shell"><div className="spinner"/><p>Loading your workspace…</p></main>;
  if (!authenticated) return <Login onLogin={() => { setAuthenticated(true); refreshDocuments().catch((e) => setError(e.message)); }} />;

  const sources: SourceItem[] = Array.isArray(answer?.sources) ? answer.sources : [];
  const verification = answer?.citation_verification || answer?.citation_checks || null;
  const pipeline = answer?.pipeline_status || answer?.pipeline || null;
  const timings = answer?.timings_ms || answer?.pipeline_timings || null;

  return <main className="app-shell">
    <header className="topbar">
      <div className="brand-lockup"><div className="brand-mark small">RI</div><div><strong>Research Intelligence RAG</strong><span>Evidence-first research workspace</span></div></div>
      <div className="top-actions"><span className="status-dot"/> Connected <button className="ghost small-button" onClick={logout}>Sign out</button></div>
    </header>

    <section className="hero">
      <div><p className="eyebrow">YOUR RESEARCH WORKSPACE</p><h1>Find the evidence.<br/><span>Understand the answer.</span></h1><p className="hero-copy">Upload technical PDFs, retrieve the most relevant passages, and generate answers with traceable sources.</p></div>
      <div className="hero-stat"><strong>{documents.length.toString().padStart(2, "0")}</strong><span>Indexed documents</span><small>Across your workspace</small></div>
    </section>

    {(error || notice) && <div className={`alert ${error ? "error" : "success"}`}>{error || notice}<button onClick={() => { setError(""); setNotice(""); }} aria-label="Dismiss">×</button></div>}

    <div className="workspace-grid">
      <aside className="panel sidebar-panel">
        <div className="panel-heading"><div><p className="eyebrow">KNOWLEDGE BASE</p><h2>Documents</h2></div><span className="count-pill">{documents.length}</span></div>
        <form onSubmit={uploadDocument} className="upload-form">
          <label className="upload-drop" htmlFor="pdf-upload"><span className="upload-icon">↑</span><strong>{uploadFile ? uploadFile.name : "Choose a PDF to upload"}</strong><small>PDF files · Up to 50 MB</small><input id="pdf-upload" type="file" accept="application/pdf,.pdf" onChange={(e) => setUploadFile(e.target.files?.[0] || null)} /></label>
          <label className="check-row"><input type="checkbox" checked={forceOcr} onChange={(e) => setForceOcr(e.target.checked)}/><span>Force OCR for this PDF</span></label>
          <button className="primary full" disabled={!uploadFile || busy}>{busy ? "Working…" : "Upload and index"}</button>
          <p className="helper">Indexing creates embeddings and uses your Gemini Embedding 2 quota.</p>
        </form>

        <div className="document-list-heading"><h3>Indexed sources</h3><button className="text-button" onClick={() => refreshDocuments().catch((e) => setError(e.message))}>Refresh</button></div>
        <div className="document-list">
          {documents.length === 0 && <p className="empty-state">No documents yet. Upload a PDF to start building your research library.</p>}
          {documents.map((doc) => <div className="document-row" key={doc.id}>
            <label className="document-select"><input type="checkbox" checked={selectedIds.includes(doc.id)} onChange={(e) => setSelectedIds((old) => e.target.checked ? [...old, doc.id] : old.filter((id) => id !== doc.id))}/><span className="pdf-icon">PDF</span><span className="document-info"><strong>{doc.title || doc.filename}</strong><small>{doc.filename}{doc.year ? ` · ${doc.year}` : ""}</small></span></label>
            <button className="delete-button" title={`Delete ${doc.filename}`} onClick={() => deleteDocument(doc)} disabled={busy}>×</button>
          </div>)}
        </div>
        <p className="selection-note">{selectedIds.length ? `${selectedIds.length} selected: ${selectedNames.join(", ")}` : "No selection: searches all indexed documents."}</p>
      </aside>

      <section className="main-column">
        <div className="panel query-panel">
          <div className="panel-heading"><div><p className="eyebrow">ASK YOUR SOURCES</p><h2>Research question</h2></div><span className="badge">Hybrid retrieval</span></div>
          <form onSubmit={runQuery}>
            <textarea value={question} onChange={(e) => setQuestion(e.target.value)} placeholder="Ask a question about your uploaded research documents…" rows={4} required minLength={3}/>
            <div className="query-controls">
              <div className="control-group"><label>Published from</label><input type="number" min="1900" max="2100" value={yearFrom} onChange={(e) => setYearFrom(e.target.value)}/></div>
              <div className="control-group"><label>Published to</label><input type="number" min="1900" max="2100" value={yearTo} onChange={(e) => setYearTo(e.target.value)}/></div>
              <div className="control-group"><label>Sources to return</label><select value={topK} onChange={(e) => setTopK(e.target.value)}><option value="5">5</option><option value="8">8</option><option value="10">10</option><option value="12">12</option></select></div>
            </div>
            <div className="option-row">
              <label className="check-row"><input type="checkbox" checked={useHyde} onChange={(e) => setUseHyde(e.target.checked)}/><span>Enable HyDE</span></label>
              <label className="check-row emphasis"><input type="checkbox" checked={retrievalOnly} onChange={(e) => setRetrievalOnly(e.target.checked)}/><span>Retrieval-only test <small>Skip Gemini chat generation</small></span></label>
            </div>
            <div className="query-footer"><p className="helper">{retrievalOnly ? "Retrieval-only mode will not call Gemini chat generation." : "Answer generation uses your configured Gemini chat quota."}</p><button className="primary query-button" disabled={busy || question.trim().length < 3 || documents.length === 0}>{busy ? "Processing…" : retrievalOnly ? "Retrieve evidence" : "Research and answer →"}</button></div>
          </form>
        </div>

        {busy && <div className="progress-panel"><div className="spinner"/><span>{busyMessage || "Processing your request…"}</span></div>}

        {answer && <>
          <div className="panel answer-panel"><div className="panel-heading"><div><p className="eyebrow">RESEARCH OUTPUT</p><h2>{retrievalOnly ? "Retrieved evidence" : "Answer"}</h2></div><span className={`badge ${retrievalOnly ? "neutral" : "success-badge"}`}>{retrievalOnly ? "Retrieval-only" : "Generated answer"}</span></div>
            {answer.answer && <div className="answer-text">{String(answer.answer)}</div>}
            {answer.error && <div className="alert error">{String(answer.error)}</div>}
            {verification && <details className="diagnostic"><summary>Citation verification</summary><pre>{JSON.stringify(verification, null, 2)}</pre></details>}
          </div>
          <div className="panel evidence-panel"><div className="panel-heading"><div><p className="eyebrow">SOURCE MATERIAL</p><h2>Retrieved passages <span className="inline-count">{sources.length}</span></h2></div></div>
            {sources.length === 0 && <p className="empty-state">No evidence passages were returned.</p>}
            <div className="source-list">{sources.map((source, index) => <article className="source-card" key={`${source.document_id || "doc"}-${source.page_start || source.page || index}-${index}`}>
              <div className="source-top"><span className="source-rank">S{index + 1}</span><span className="source-title">{source.section || source.title || source.filename || "Retrieved passage"}</span><span className="source-page">{source.page_start ? `Pages ${source.page_start}${source.page_end && source.page_end !== source.page_start ? `–${source.page_end}` : ""}` : source.page ? `Page ${source.page}` : "Source"}</span></div>
              <p>{source.text || "Source text was not included in the response."}</p>
              <div className="score-row">{source.rerank_score !== undefined && <span>Reranker {Number(source.rerank_score).toFixed(3)}</span>}{source.dense_score !== undefined && <span>Dense {Number(source.dense_score).toFixed(3)}</span>}{source.bm25_score !== undefined && <span>BM25 {Number(source.bm25_score).toFixed(3)}</span>}</div>
            </article>)}</div>
          </div>
          {pipeline && <details className="panel diagnostic"><summary>Pipeline status and diagnostics</summary><pre>{JSON.stringify(pipeline, null, 2)}</pre></details>}
          {timings && <details className="panel diagnostic"><summary>Pipeline timings</summary><pre>{JSON.stringify(timings, null, 2)}</pre></details>}
        </>}

        <div className="panel quality-panel"><div className="panel-heading"><div><p className="eyebrow">DOCUMENT DIAGNOSTICS</p><h2>Inspect source quality</h2></div></div>
          <div className="quality-controls"><select value={qualityId} onChange={(e) => { setQualityId(e.target.value); setQualityResult(null); }} disabled={!documents.length}><option value="">Choose a document</option>{documents.map((d) => <option key={d.id} value={d.id}>{d.filename}</option>)}</select><label className="check-row"><input type="checkbox" checked={compareOcr} onChange={(e) => setCompareOcr(e.target.checked)}/><span>Compare embedded text against OCR</span></label><button className="secondary" onClick={inspectQuality} disabled={!qualityId || busy}>Inspect PDF</button></div>
          {qualityResult && <><div className="quality-summary"><span>Status: <strong>{qualityResult.quality?.status || "unknown"}</strong></span><span>Indexable: <strong>{String(qualityResult.quality?.indexable ?? "unknown")}</strong></span><span>Pages: <strong>{qualityResult.quality?.page_count ?? "—"}</strong></span><span>Chunks: <strong>{qualityResult.quality?.indexed_chunk_count ?? qualityResult.proposed_rechunking_preview?.child_chunk_count ?? "—"}</strong></span></div><details className="diagnostic" open><summary>Quality report and chunk preview</summary><pre>{JSON.stringify(qualityResult, null, 2)}</pre></details><button className="secondary" onClick={reindexDocument} disabled={busy}>Re-index selected document (uses embedding quota)</button></>}
        </div>
      </section>
    </div>
    <footer className="footer">Research Intelligence RAG <span>Grounded answers · Hybrid retrieval · Traceable evidence</span></footer>
  </main>;
}
