import time
import re
from threading import RLock
from sqlalchemy import select
from app.db.models import Chunk, ParentChunk
from app.core.config import settings
from app.retrieval.bm25 import BM25Index
from app.retrieval.rrf import reciprocal_rank_fusion
from app.retrieval.reranker import rerank
from app.retrieval.vector import vector_search
from app.retrieval.dedup import _duplicate_signature, suppress_duplicate_sources
from app.ingestion.quality import analyze_retrieved_source_quality

# Backward-compatible private alias used by older internal tests/extensions.
_suppress_duplicate_sources = suppress_duplicate_sources
from app.services.query import rewrite_queries, hyde_query
from app.services.compression import compress
from app.services.citations import verify_citations, verify_citations_deterministic, verify_evidence_spans
from app.services.llm import embed, generate, query_embedding_cache_info
from app.services.embedding_profile import ensure_embedding_model_compatible
from app.core.logging import logger

_bm25 = BM25Index()
_bm25_lock = RLock()
_bm25_generation = 0
_bm25_built_generation = -1


def invalidate_bm25():
    """Mark the process-local lexical index stale, including under concurrency."""
    global _bm25_generation
    with _bm25_lock:
        _bm25_generation += 1


def rebuild_bm25(db):
    """Build a consistent BM25 snapshot for this API process.

    The lock prevents a concurrent invalidation from being overwritten by a
    query that began rebuilding from an older database snapshot. This cache
    remains process-local; multi-worker deployments need a shared index.
    """
    global _bm25_built_generation
    with _bm25_lock:
        if _bm25_built_generation == _bm25_generation:
            return len(_bm25.rows)
        target_generation = _bm25_generation
        rows = db.execute(
            select(
                Chunk.id, Chunk.text, Chunk.document_id, Chunk.parent_id, Chunk.page,
                Chunk.page_start, Chunk.page_end, Chunk.section, Chunk.metadata_json
            ).order_by(Chunk.id)
        ).all()
        _bm25.build(rows)
        _bm25_built_generation = target_generation
        return len(rows)


def _parent_expand(db, candidates: list[dict], document_ids=None):
    parent_ids = list(dict.fromkeys(c.get("parent_id") for c in candidates if c.get("parent_id")))
    if not parent_ids:
        return candidates
    stmt = select(ParentChunk).where(ParentChunk.id.in_(parent_ids))
    if document_ids is not None:
        if not document_ids:
            return []
        stmt = stmt.where(ParentChunk.document_id.in_(document_ids))
    parents = {p.id: p for p in db.execute(stmt).scalars().all()}
    out = []
    for c in candidates:
        p = parents.get(c.get("parent_id"))
        if p:
            out.append({
                **c,
                "parent_text": p.text,
                "parent_page_start": p.page_start,
                "parent_page_end": p.page_end,
                "parent_section": p.section,
                "parent_metadata": p.metadata_json or {},
                "child_page_ranges": c.get("metadata", {}).get("child_page_ranges", []),
            })
    return out


def retrieve_candidates(db, question: str, document_ids=None, use_hyde=False, candidate_k=24, use_multi_query=None, use_bm25=True, use_vector=True):
    # Vector comparisons are only valid within one embedding space. A BM25-only
    # ablation does not need this guard because it never compares embeddings.
    if use_vector:
        ensure_embedding_model_compatible(db)
    if use_multi_query is None:
        use_multi_query = settings.enable_multi_query
    requested_multi_query = bool(use_multi_query)
    requested_hyde = bool(use_hyde)
    # Enforce the quota policy at the retrieval boundary as well as in the API
    # orchestrator. This protects direct callers such as scripts/evaluate.py.
    if settings.gemini_free_tier_mode:
        use_multi_query = False
        use_hyde = False
    stage_status = {
        "multi_query": ("suppressed_free_tier_mode" if settings.gemini_free_tier_mode and requested_multi_query
                        else ("disabled" if not use_multi_query else "ok")),
        "hyde": ("suppressed_free_tier_mode" if settings.gemini_free_tier_mode and requested_hyde
                 else ("disabled" if not use_hyde else "ok")),
    }
    retrieval_metrics = {
        "vector_enabled": bool(use_vector),
        "bm25_enabled": bool(use_bm25),
        "query_count": 1,
        "dense_result_count": 0,
        "dense_unique_candidate_count": 0,
        "bm25_candidate_count": 0,
        "rrf_fused_candidate_count": 0,
        "returned_candidate_count": 0,
        "timings_ms": {},
    }
    if use_vector:
        embed_started = time.perf_counter()
        try:
            queries = rewrite_queries(question, use_multi_query)
        except Exception:
            logger.exception("Query rewriting failed; falling back to the original query")
            queries = [question]
            if use_multi_query:
                stage_status["multi_query"] = "fallback"
        if use_hyde:
            try:
                hypothetical = hyde_query(question).strip()
                if hypothetical and hypothetical.casefold() not in {q.casefold() for q in queries}:
                    queries.append(hypothetical)
            except Exception:
                logger.exception("HyDE generation failed; continuing without HyDE")
                stage_status["hyde"] = "fallback"
    else:
        queries = [question]
        if use_multi_query:
            stage_status["multi_query"] = "skipped_no_vector"
        if use_hyde:
            stage_status["hyde"] = "skipped_no_vector"
    retrieval_metrics["query_count"] = len(queries)
    dense_lists = []
    candidate_trace = {}
    if use_vector:
        cache_before = query_embedding_cache_info()
        vectors = embed(queries)
        cache_after = query_embedding_cache_info()
        retrieval_metrics["query_embedding_cache"] = {
            "hits": cache_after["hits"] - cache_before["hits"],
            "misses": cache_after["misses"] - cache_before["misses"],
            "size": cache_after["size"],
            "max_size": cache_after["max_size"],
            "ttl_seconds": cache_after["ttl_seconds"],
        }
        retrieval_metrics["timings_ms"]["query_embedding_ms"] = round(
            (time.perf_counter() - embed_started) * 1000, 1
        )
        vector_started = time.perf_counter()
        for query_index, (q, qvec) in enumerate(zip(queries, vectors)):
            rows = vector_search(db, q, document_ids, settings.top_k_vector, query_vector=qvec)
            dense_lists.append([(r["id"], r["score"], r) for r in rows])
            retrieval_metrics["dense_result_count"] += len(rows)
            for rank, row in enumerate(rows, start=1):
                trace = candidate_trace.setdefault(row["id"], {})
                if "dense_rank" not in trace or rank < trace["dense_rank"]:
                    trace["dense_rank"] = rank
                    trace["dense_score"] = float(row["score"])
                    trace["dense_query_index"] = query_index
        retrieval_metrics["timings_ms"]["vector_search_ms"] = round(
            (time.perf_counter() - vector_started) * 1000, 1
        )
        retrieval_metrics["dense_unique_candidate_count"] = sum(
            1 for trace in candidate_trace.values() if "dense_rank" in trace
        )
    if use_bm25:
        # Serialize rebuilding and searching so a concurrent rebuild cannot
        # expose mismatched BM25 rows and scores to this request.
        with _bm25_lock:
            bm25_build_started = time.perf_counter()
            rebuild_bm25(db)
            retrieval_metrics["timings_ms"]["bm25_index_ms"] = round(
                (time.perf_counter() - bm25_build_started) * 1000, 1
            )
            bm25_search_started = time.perf_counter()
            lexical = _bm25.search_scored(question, settings.top_k_bm25, document_ids)
            retrieval_metrics["timings_ms"]["bm25_search_ms"] = round(
                (time.perf_counter() - bm25_search_started) * 1000, 1
            )
    else:
        lexical = []
    retrieval_metrics["bm25_candidate_count"] = len(lexical)
    lexical_list = [
        (row[0], score, {
            "id": row[0], "text": row[1], "document_id": row[2], "parent_id": row[3],
            "page": row[4], "page_start": row[5], "page_end": row[6], "section": row[7], "metadata": row[8]
        })
        for row, score, _rank in lexical
    ]
    for row, score, rank in lexical:
        trace = candidate_trace.setdefault(row[0], {})
        trace["bm25_rank"] = rank
        trace["bm25_score"] = float(score)
    fusion_started = time.perf_counter()
    fused = reciprocal_rank_fusion(*dense_lists, lexical_list)
    retrieval_metrics["timings_ms"]["rrf_fusion_ms"] = round(
        (time.perf_counter() - fusion_started) * 1000, 1
    )
    retrieval_metrics["rrf_fused_candidate_count"] = len(fused)
    candidates = []
    for rank, (item_id, rrf_score, payload) in enumerate(fused[:candidate_k], start=1):
        candidates.append({
            **payload,
            **candidate_trace.get(item_id, {}),
            "rrf_rank": rank,
            "rrf_score": float(rrf_score),
            "ranking_source": "rrf",
        })
    retrieval_metrics["returned_candidate_count"] = len(candidates)
    stage_status["retrieval_metrics"] = retrieval_metrics
    return candidates, queries, stage_status


def _matching_spans(text: str, evidence: str):
    """Find every whitespace-tolerant occurrence of evidence in text."""
    words = evidence.split()
    if not words:
        return []
    pattern = r"\s+".join(re.escape(w) for w in words)
    return [m.span() for m in re.finditer(pattern, text, flags=re.IGNORECASE)]


def _span_pages(ranges, start, end):
    pages = [int(r[0]) for r in ranges if start < int(r[2]) and end > int(r[1])]
    return (min(pages), max(pages)) if pages else None


def _annotate_evidence_pages(source: dict):
    evidence = str(source.get("evidence", "")).strip()
    if not evidence:
        return source

    # Prefer an exact occurrence inside the retrieved child. This is the most
    # precise evidence locator because child_page_ranges use child-text coordinates.
    retrieval_text = str(source.get("retrieval_text", ""))
    child_ranges = source.get("child_page_ranges") or source.get("metadata", {}).get("child_page_ranges") or []
    child_matches = _matching_spans(retrieval_text, evidence) if retrieval_text else []
    if child_matches and child_ranges:
        pages = _span_pages(child_ranges, *child_matches[0])
        if pages:
            source["evidence_page_start"], source["evidence_page_end"] = pages
            source["evidence_page_source"] = "retrieved_child"
            return source

    # Otherwise locate all occurrences in the context text. If several exist,
    # prefer the occurrence overlapping the retrieved child's source pages.
    text = str(source.get("text", ""))
    ranges = source.get("page_ranges") or []
    matches = _matching_spans(text, evidence)
    if not matches:
        return source
    candidates = []
    retrieval_pages = set()
    if source.get("retrieval_page_start") is not None:
        retrieval_pages.update(range(int(source["retrieval_page_start"]), int(source.get("retrieval_page_end") or source["retrieval_page_start"]) + 1))
    for span in matches:
        pages = _span_pages(ranges, *span)
        if pages:
            overlap = bool(retrieval_pages.intersection(range(pages[0], pages[1] + 1)))
            candidates.append((0 if overlap else 1, span[0], pages))
    if not candidates:
        return source
    _, _, pages = min(candidates)
    source["evidence_page_start"], source["evidence_page_end"] = pages
    source["evidence_page_source"] = "context_preferred" if len(matches) > 1 else "context"
    return source

def answer_question(db, question: str, document_ids=None, top_k=None, use_hyde=False, retrieval_only=False):
    top_k = settings.default_top_k if top_k is None else top_k
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")
    rerank_pool_multiplier = 3
    retrieval_k = max(settings.retrieval_candidate_k, top_k * 4)
    timings = {}
    effective_multi_query = settings.enable_multi_query and not settings.gemini_free_tier_mode
    effective_hyde = bool(use_hyde and not settings.gemini_free_tier_mode and not retrieval_only)
    effective_compression = bool(settings.enable_compression and not settings.gemini_free_tier_mode and not retrieval_only)
    effective_citation_audit = bool(settings.enable_citation_audit and not settings.gemini_free_tier_mode)
    pipeline_status = {
        "multi_query": "enabled" if effective_multi_query and not retrieval_only else (
            "suppressed_free_tier_mode" if settings.enable_multi_query and settings.gemini_free_tier_mode else "disabled"
        ),
        "hyde": "enabled" if effective_hyde else (
            "suppressed_free_tier_mode" if use_hyde and settings.gemini_free_tier_mode else "disabled"
        ),
        "answer_generation": "skipped_retrieval_only" if retrieval_only else "pending",
        "reranker": "ok",
        "compression": {"configured": bool(settings.enable_compression), "used": False,
                        "status": "configured" if effective_compression else (
                            "suppressed_free_tier_mode" if settings.enable_compression and settings.gemini_free_tier_mode else "disabled"
                        )},
        "citation_audit": "ok" if effective_citation_audit else (
            "suppressed_free_tier_mode" if settings.enable_citation_audit and settings.gemini_free_tier_mode else "disabled"
        ),
    }
    start = time.perf_counter()
    candidates, queries, retrieval_status = retrieve_candidates(
        db, question, document_ids, use_hyde=effective_hyde,
        candidate_k=retrieval_k, use_multi_query=(False if retrieval_only else effective_multi_query),
    )
    pipeline_status.update(retrieval_status)
    # Retrieval-only is a deliberate execution mode, not a degraded run. Keep
    # every skipped LLM stage explicit even if retrieval_candidates reports
    # its own generic "disabled" state. This prevents misleading diagnostics.
    if retrieval_only:
        pipeline_status["multi_query"] = "skipped_retrieval_only"
        pipeline_status["hyde"] = "skipped_retrieval_only"
        pipeline_status["answer_generation"] = "skipped_retrieval_only"
        pipeline_status["citation_audit"] = "skipped_retrieval_only"
    pipeline_status["reranker_input_count"] = len(candidates)
    if settings.gemini_free_tier_mode and not retrieval_only:
        if settings.enable_multi_query:
            pipeline_status["multi_query"] = "suppressed_free_tier_mode"
        if use_hyde:
            pipeline_status["hyde"] = "suppressed_free_tier_mode"
    timings["retrieval_ms"] = round((time.perf_counter() - start) * 1000, 1)

    start = time.perf_counter()
    rerank_k = min(len(candidates), max(top_k * rerank_pool_multiplier, top_k))
    if not settings.enable_reranker:
        pipeline_status["reranker"] = "disabled"
        reranked = [{**c, "ranking_source": "rrf"} for c in candidates[:rerank_k]]
    else:
        try:
            reranked = rerank(question, candidates, rerank_k)
        except Exception:
            logger.exception("Reranker unavailable; falling back to RRF ordering")
            pipeline_status["reranker"] = "fallback"
            reranked = [{**c, "ranking_source": "rrf"} for c in candidates[:rerank_k]]
        else:
            reranked = [{**c, "ranking_source": "reranker"} for c in reranked]
    pipeline_status["reranker_output_count"] = len(reranked)
    expanded = _parent_expand(db, reranked, document_ids)
    pipeline_status["parent_expansion_count"] = len(expanded)

    # Older indexes may predate the ingestion quality gate. Inspect distinct
    # parent passages before building an LLM prompt so placeholder content is
    # never presented as trustworthy evidence or sent for answer generation.
    retrieved_quality = analyze_retrieved_source_quality(expanded)
    pipeline_status["source_quality"] = {
        "status": retrieved_quality["status"],
        "indexable": retrieved_quality["indexable"],
        "unique_question_number_count": retrieved_quality["unique_question_number_count"],
        "placeholder_pattern_counts": retrieved_quality["placeholder_pattern_counts"],
        "repeated_sentence_groups": retrieved_quality["repeated_sentence_groups"],
        "blocking_reasons": retrieved_quality["blocking_reasons"],
        "warnings": retrieved_quality["warnings"],
    }
    source_quality_rejected = not retrieved_quality["indexable"]
    if source_quality_rejected:
        pipeline_status["source_quality_guard"] = "blocked_unreliable_placeholder_content"
        pipeline_status["answer_generation"] = "skipped_source_quality"
        pipeline_status["citation_audit"] = "skipped_source_quality"
        reranked = []
    else:
        pipeline_status["source_quality_guard"] = "passed"

    # Keep the strongest child hit for each parent, then choose final parents.
    # An explicit quality rejection must remain empty; never repopulate sources
    # from the pre-filter candidate list.
    if source_quality_rejected:
        ordered_sources = []
        duplicate_count = 0
    else:
        unique = {}
        for item in expanded:
            key = item.get("parent_id") or item["id"]
            score = item.get("rerank_score") if item.get("ranking_source") == "reranker" else item.get("rrf_score", float("-inf"))
            current = unique.get(key)
            current_score = (current.get("rerank_score") if current.get("ranking_source") == "reranker"
                             else current.get("rrf_score", float("-inf"))) if current else float("-inf")
            if current is None or score > current_score:
                unique[key] = item
        if any(x.get("ranking_source") == "reranker" for x in unique.values()):
            ordered_sources = sorted(unique.values(), key=lambda x: x.get("rerank_score", float("-inf")), reverse=True)
        else:
            ordered_sources = sorted(unique.values(), key=lambda x: (-x.get("rrf_score", float("-inf")), x.get("rrf_rank", 10**9)))
        _deduplicated, duplicate_count = suppress_duplicate_sources(ordered_sources)
        ordered_sources = _deduplicated
    reranked = ordered_sources
    reranked = reranked[:top_k]
    pipeline_status["duplicate_sources_suppressed"] = duplicate_count
    pipeline_status["final_source_count"] = len(reranked)

    for item in reranked:
        item["retrieval_text"] = item["text"]
        item["retrieval_page_start"] = item.get("page_start")
        item["retrieval_page_end"] = item.get("page_end")
        if item.get("parent_text"):
            item["text"] = item["parent_text"]
            item["context_page_start"] = item["parent_page_start"]
            item["context_page_end"] = item["parent_page_end"]
            item["page_ranges"] = item.get("parent_metadata", {}).get("parent_page_ranges", [])
            item["section"] = item.get("parent_section") or item.get("section")
    timings["rerank_ms"] = round((time.perf_counter() - start) * 1000, 1)

    start = time.perf_counter()
    try:
        if source_quality_rejected:
            compressed = []
            pipeline_status["compression"] = {
                "configured": bool(settings.enable_compression),
                "used": False,
                "status": "skipped_source_quality",
            }
        else:
            compressed = compress(question, reranked) if effective_compression else []
        if retrieval_only and not source_quality_rejected:
            pipeline_status["compression"] = {"configured": bool(settings.enable_compression), "used": False, "status": "skipped_retrieval_only"}
        elif effective_compression and compressed:
            pipeline_status["compression"] = {"configured": True, "used": True, "status": "used"}
        elif effective_compression:
            pipeline_status["compression"] = {"configured": True, "used": False, "status": "fallback"}
    except Exception:
        logger.exception("Compression failed; using full retrieved source text")
        compressed = []
        pipeline_status["compression"] = {"configured": True, "used": False, "status": "fallback"}
    sources = compressed if compressed else reranked
    source_representation = "compressed" if compressed else "retrieved"
    # Citation auditing must work whether compression is enabled, disabled,
    # or unavailable.  Reranked sources normally have only retrieval text, so
    # use that exact source text as verified evidence when no compressor
    # produced an evidence span.
    for source in sources:
        source["source_representation"] = source_representation
        if not str(source.get("evidence", "")).strip():
            source["evidence"] = str(source.get("text", ""))
            source["evidence_verified"] = bool(source["evidence"].strip())
        _annotate_evidence_pages(source)
    timings["compression_ms"] = round((time.perf_counter() - start) * 1000, 1)

    context_parts = []
    for i, s in enumerate(sources):
        s["citation_id"] = f"S{i+1}"
        page_start = s.get("evidence_page_start") or s.get("retrieval_page_start") or s.get("context_page_start") or s.get("page_start") or "?"
        page_end = s.get("evidence_page_end") or s.get("retrieval_page_end") or s.get("context_page_end") or s.get("page_end") or page_start
        page_label = str(page_start) if page_start == page_end else f"{page_start}-{page_end}"
        context_parts.append(
            f"[S{i+1}] Document={s.get('document_id','unknown')} Pages={page_label} "
            f"Section={s.get('section') or s.get('parent_section') or '?'}\n"
            f"{s.get('evidence', s.get('text', ''))}"
        )

    if retrieval_only:
        evidence_span_failures = verify_evidence_spans(sources)
        if not source_quality_rejected:
            pipeline_status["answer_generation"] = "skipped_retrieval_only"
        verification = {
            "valid": None,
            "status": "not_applicable",
            "semantic_audit": "not_run",
            "reason": (
                "source_quality_rejected_placeholder_content" if source_quality_rejected
                else "retrieval_only_mode_does_not_generate_an_answer"
            ),
            "evidence_span_failures": evidence_span_failures,
        }
        timings["generation_ms"] = 0.0
        timings["citation_verification_ms"] = 0.0
        timings["total_ms"] = round(sum(timings.values()), 1)
        return {
            "answer": (
                "Retrieval was stopped because the selected document passages contain repeated placeholder/template text, "
                "not reliable OOP explanations. Replace the source PDF with a complete document before testing again."
                if source_quality_rejected else
                "Retrieval-only test completed. Gemini chat generation was skipped."
            ),
            "sources": sources,
            "citation_verification": verification,
            "pipeline_status": pipeline_status,
            "queries": queries,
            "timings_ms": timings,
        }

    if not context_parts:
        quality_blocked = bool(source_quality_rejected)
        return {
            "answer": (
                "I did not generate an answer because the retrieved document content appears to be repeated placeholder/template text, "
                "not substantive evidence. Replace the PDF with a complete source document and index it again."
                if quality_blocked else
                "I could not find relevant evidence in the selected documents."
            ),
            "sources": [],
            "citation_verification": {
                "valid": False,
                "status": "not_applicable" if quality_blocked else "failed",
                "reason": "source_quality_rejected_placeholder_content" if quality_blocked else "no_retrieved_evidence",
            },
            "pipeline_status": pipeline_status,
            "queries": queries,
            "timings_ms": {**timings, "generation_ms": 0.0, "citation_verification_ms": 0.0,
                           "total_ms": round(sum(timings.values()), 1)},
        }

    prompt = (
        "Answer the research question using ONLY the supplied evidence. Compare documents when asked. "
        "If evidence is insufficient, explicitly say so. Every factual claim must have one or more citations "
        "in [S1], [S2] format. Never cite a source that does not support the claim.\n\n"
        f"Question: {question}\n\nEvidence:\n\n" + "\n\n".join(context_parts)
    )
    start = time.perf_counter()
    answer = generate(prompt, system="You are a rigorous research assistant. Use only supplied evidence. Cite every factual claim. If evidence is insufficient, say so.")
    pipeline_status["answer_generation"] = "completed"
    timings["generation_ms"] = round((time.perf_counter() - start) * 1000, 1)

    start = time.perf_counter()
    verification = (
        verify_citations(answer, sources)
        if effective_citation_audit
        else verify_citations_deterministic(answer, sources)
    )
    if effective_citation_audit:
        if verification.get("audit_unavailable"):
            pipeline_status["citation_audit"] = "unavailable"
            verification["status"] = "unavailable"
        elif verification.get("valid"):
            verification["status"] = "passed"
        else:
            verification["status"] = "failed"
    if (effective_citation_audit and not verification.get("valid")
            and not verification.get("audit_unavailable") and sources):
        repair_prompt = (
            "Rewrite the answer so every factual claim is explicitly supported by the supplied evidence. "
            "Use only the evidence. Keep or remove claims as needed; never invent facts. Every factual claim "
            "must have citations like [S1]. Return only the corrected answer.\n\n"
            f"Original answer:\n{answer}\n\nAudit:\n{verification}\n\nEvidence:\n" +
            "\n".join(f"[S{i+1}] {s.get('evidence', s.get('text', ''))}" for i, s in enumerate(sources))
        )
        original_answer = answer
        original_verification = verification
        try:
            repaired = generate(repair_prompt, system="You are a strict research editor. Produce a grounded answer with valid citations only.")
            repaired_verification = verify_citations(repaired, sources)
            # Never replace the original answer with an unverified repair.
            if repaired_verification.get("valid"):
                repaired_verification["status"] = "passed"
                answer, verification = repaired, repaired_verification
            else:
                answer, verification = original_answer, original_verification
        except Exception:
            answer, verification = original_answer, original_verification
    timings["citation_verification_ms"] = round((time.perf_counter() - start) * 1000, 1)
    timings["total_ms"] = round(sum(timings.values()), 1)
    return {"answer": answer, "sources": sources, "citation_verification": verification,
            "pipeline_status": pipeline_status, "queries": queries, "timings_ms": timings}
