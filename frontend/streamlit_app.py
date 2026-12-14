import os
import requests
import streamlit as st

st.set_page_config(page_title="Research Intelligence RAG", layout="wide")
API = st.sidebar.text_input("API URL", os.getenv("API_URL", "http://localhost:8000"))
st.title("Research Intelligence RAG")
st.caption("Multi-document research assistant with hybrid retrieval, RRF, reranking, parent-context expansion, compression, and citation auditing.")

with st.sidebar:
    st.header("Upload")
    uploaded = st.file_uploader("PDF", type=["pdf"])
    force_upload_ocr = st.checkbox(
        "Force OCR for this PDF",
        value=False,
        help="Use when the PDF has a long but incorrect embedded text layer. Requires Tesseract and takes longer.",
    )
    if uploaded and st.button("Index PDF"):
        try:
            r = requests.post(
                f"{API}/documents/upload",
                files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")},
                data={"force_ocr": str(force_upload_ocr).lower()},
                timeout=300,
            )
            if r.ok:
                upload_result = r.json()
                st.success(upload_result)
                if upload_result.get("source_quality"):
                    with st.expander("PDF source-quality report"):
                        st.json(upload_result["source_quality"])
            else:
                try:
                    error_payload = r.json()
                    detail = error_payload.get("detail", error_payload)
                    if isinstance(detail, dict):
                        st.error(detail.get("message", str(detail)))
                        if detail.get("source_quality"):
                            with st.expander("Why this PDF was rejected", expanded=True):
                                st.json(detail["source_quality"])
                    else:
                        st.error(str(detail))
                except ValueError:
                    st.error(r.text)
        except requests.RequestException as exc:
            st.error(f"API unavailable: {exc}")

try:
    docs_response = requests.get(f"{API}/documents", timeout=10)
    if docs_response.ok:
        docs = docs_response.json()
        if not isinstance(docs, list):
            raise ValueError("The API returned an unexpected documents response")
    else:
        docs = []
        st.warning(f"Could not load documents: HTTP {docs_response.status_code}")
except (requests.RequestException, ValueError) as exc:
    docs = []
    st.warning(f"Could not load documents: {exc}")

st.subheader("Documents")
doc_by_id = {str(d["id"]): d for d in docs if isinstance(d, dict) and d.get("id")}
selected_ids = st.multiselect(
    "Search selected documents (leave empty to search all)",
    options=list(doc_by_id),
    format_func=lambda document_id: (
        f"{doc_by_id[document_id]['filename']}"
        + (f" ({doc_by_id[document_id]['year']})" if doc_by_id[document_id].get("year") else "")
    ),
)
if docs:
    for d in docs:
        cols = st.columns([6, 1])
        cols[0].caption(f"{d['filename']} — {d.get('title') or 'Untitled'}")
        if cols[1].button("Delete", key=f"del-{d['id']}"):
            try:
                r = requests.delete(f"{API}/documents/{d['id']}", timeout=30)
                if r.ok:
                    st.rerun()
                st.error(r.text)
            except requests.RequestException as exc:
                st.error(f"Could not delete document: {exc}")

if doc_by_id:
    quality_document_id = st.selectbox(
        "Inspect original PDF quality",
        options=list(doc_by_id),
        format_func=lambda document_id: doc_by_id[document_id]["filename"],
    )
    compare_ocr = st.checkbox(
        "Compare embedded PDF text against OCR",
        value=False,
        help="Runs OCR on every page and compares the visible-page text with the embedded text layer. It does not re-index or call Gemini.",
    )
    if st.button("Analyze source PDF and indexed chunks"):
        try:
            quality_response = requests.get(
                f"{API}/documents/{quality_document_id}/quality",
                params={"compare_ocr": compare_ocr},
                timeout=180 if compare_ocr else 60,
            )
            if quality_response.ok:
                quality_result = quality_response.json()
                st.json(quality_result)
                if compare_ocr:
                    with st.expander("Embedded text vs OCR comparison", expanded=True):
                        st.json(quality_result.get("ocr_comparison", {}))
                preview = quality_result.get("proposed_rechunking_preview", {})
                with st.expander("Proposed chunk preview"):
                    st.write({k: preview.get(k) for k in ["parent_count", "child_chunk_count", "question_answer_chunk_count", "section_aware_chunk_count"]})
                    st.json(preview.get("sample_chunks", []))
                quality = quality_result.get("quality", {})
                warnings = quality.get("warnings", [])
                if not quality.get("indexable", True):
                    st.error("This PDF contains repeated answer-template placeholders and should not be re-indexed. Replace or correct the source PDF first.")
                elif warnings:
                    st.warning("Source-quality warnings were detected. Inspect the original PDF before re-indexing.")
                else:
                    st.success("No repeated-text or extraction-coverage warnings were detected.")
            else:
                st.error(f"Quality analysis failed: HTTP {quality_response.status_code} — {quality_response.text}")
        except requests.RequestException as exc:
            st.error(f"Could not analyze the original PDF: {exc}")

    st.caption("Re-indexing replaces this document's stored chunks only after all new embeddings are created successfully.")
    force_reindex_ocr = st.checkbox(
        "Use forced OCR during re-indexing",
        value=False,
        help="Select only after checking the OCR comparison. OCR text is used when Tesseract succeeds.",
    )
    confirm_reindex = st.checkbox(
        "I understand re-indexing calls Gemini Embedding 2 and consumes embedding quota",
        value=False,
    )
    if st.button("Re-index selected document"):
        if not confirm_reindex:
            st.warning("Confirm the embedding-quota impact before re-indexing.")
        else:
            try:
                reindex_response = requests.post(
                    f"{API}/documents/{quality_document_id}/reindex",
                    params={"force_ocr": force_reindex_ocr},
                    timeout=(10, 600),
                )
                if reindex_response.ok:
                    reindex_result = reindex_response.json()
                    st.success(
                        f"Re-indexed {reindex_result.get('filename')}: "
                        f"{reindex_result.get('parents')} parents, {reindex_result.get('chunks')} chunks."
                    )
                    st.json(reindex_result.get("source_quality", {}))
                elif reindex_response.status_code == 429:
                    st.error("Gemini Embedding 2 quota is exhausted. Existing indexed chunks were preserved.")
                else:
                    st.error(f"Re-indexing failed: HTTP {reindex_response.status_code} — {reindex_response.text}")
            except requests.RequestException as exc:
                st.error(f"Could not re-index the selected document: {exc}")

question = st.text_area("Research question", placeholder="Compare the approaches and limitations across the uploaded papers.")
hyde = st.checkbox("Enable HyDE", value=False, help="Uses an additional Gemini chat request; keep disabled while using a limited free-tier quota.")
retrieval_only = st.checkbox("Retrieval-only test (skip Gemini chat generation)", value=False, help="Tests embeddings, vector search, BM25, RRF and reranking. Query embeddings still use the embedding API.")
col1, col2 = st.columns(2)
year_from = col1.number_input("Published from", min_value=1900, max_value=2100, value=1900)
year_to = col2.number_input("Published to", min_value=1900, max_value=2100, value=2100)

if st.button("Research") and question.strip():
    ids = selected_ids
    spinner_text = "Retrieving and reranking evidence (no chat request)..." if retrieval_only else "Retrieving evidence and generating your answer..."
    with st.spinner(spinner_text):
        try:
            r = requests.post(f"{API}/query", json={"question": question, "document_ids": ids, "top_k": 8, "use_hyde": (hyde and not retrieval_only), "retrieval_only": retrieval_only, "year_from": int(year_from) if year_from > 1900 else None, "year_to": int(year_to) if year_to < 2100 else None}, timeout=(5, 120))
        except requests.RequestException as exc:
            st.error(f"API unavailable: {exc}")
            st.stop()
    if r.ok:
        result = r.json()
        if result.get("pipeline_status", {}).get("answer_generation") == "skipped_retrieval_only":
            st.info(result.get("answer", "Retrieval-only test completed; chat generation was skipped."))
        else:
            st.markdown("### Answer")
            st.write(result["answer"])
        pipeline_status = result.get("pipeline_status", {})
        if pipeline_status.get("source_quality_guard") == "blocked_unreliable_placeholder_content":
            st.error("The retrieved passages were rejected because they contain repeated placeholder/template text. No answer was generated. Replace the source PDF with a complete document.")
            with st.expander("Source-quality diagnosis", expanded=True):
                st.json(pipeline_status.get("source_quality", {}))
        verification = result["citation_verification"]
        st.markdown("### Citation checks")
        st.write({k: verification.get(k) for k in ["valid", "citation_completeness", "support_rate", "cited", "invalid", "evidence_span_failures", "semantic_audit", "status"] if k in verification})
        if verification.get("invalid"):
            st.warning(f"Invalid citation IDs: {verification['invalid']}")
        st.markdown("### Retrieved evidence")
        st.caption("Cross-Encoder values are raw relevance logits. Negative scores are valid; compare their ordering within the same query/model, not against zero.")
        for s in result["sources"]:
            page_start = s.get("evidence_page_start") or s.get("retrieval_page_start") or s.get("page_start") or s.get("parent_page_start", "?")
            page_end = s.get("evidence_page_end") or s.get("retrieval_page_end") or s.get("page_end") or s.get("parent_page_end", page_start)
            page = str(page_start) if page_start == page_end else f"{page_start}-{page_end}"
            with st.expander(f"[{s.get('citation_id')}] page {page} — {s.get('section') or s.get('parent_section') or 'Unknown'}"):
                st.write(s.get("evidence", s["text"]))
                if s.get("ranking_source") == "reranker":
                    rank_info = f"rerank_score={float(s.get('rerank_score', 0.0)):.4f}"
                else:
                    rank_info = f"rrf_score={float(s.get('rrf_score', 0.0)):.6f} rrf_rank={s.get('rrf_rank', '?')}"
                dense_info = (
                    f"dense_rank={s.get('dense_rank', '-')} dense_score={float(s.get('dense_score', 0.0)):.4f}"
                    if s.get("dense_rank") is not None else "dense=not_in_top_k"
                )
                bm25_info = (
                    f"bm25_rank={s.get('bm25_rank', '-')} bm25_score={float(s.get('bm25_score', 0.0)):.4f}"
                    if s.get("bm25_rank") is not None else "bm25=no_lexical_match"
                )
                metadata = s.get("metadata") or {}
                qa_info = f"question={metadata.get('question_number')}" if metadata.get("question_number") is not None else ""
                strategy_info = metadata.get("chunking_strategy", "unknown")
                st.caption(
                    f"document_id={s.get('document_id', 'unknown')} ranking_source={s.get('ranking_source', 'unknown')} "
                    f"{rank_info} | {dense_info} | {bm25_info} | chunking={strategy_info} {qa_info}"
                )
        with st.expander("Pipeline status"):
            st.json(result.get("pipeline_status", {}))
        with st.expander("Query transformations"):
            st.write(result.get("queries", []))
        with st.expander("Pipeline timings"):
            st.json(result.get("timings_ms", {}))
    else:
        if r.status_code == 429:
            st.error("Gemini API quota is exhausted for this request. It was stopped without repeated retries. Check the model-specific quota and retry after reset; your configured model was not changed.")
        elif r.status_code == 503:
            st.error("Gemini or a required retrieval dependency is temporarily unavailable. The request stopped after bounded retries; your indexed documents were preserved.")
        else:
            st.error(r.text)
