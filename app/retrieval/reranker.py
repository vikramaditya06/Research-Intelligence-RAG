"""Optional Cross-Encoder reranking.

The dependency and model are loaded on first use so the API can start and the
RRF fallback can operate even when sentence-transformers or model downloads
are unavailable.
"""

from app.core.config import settings
from threading import Lock
import math

_model = None
_model_lock = Lock()


def rerank(query: str, candidates: list[dict], top_k: int):
    global _model
    if not candidates or top_k <= 0:
        return []
    if _model is None:
        with _model_lock:
            if _model is None:
                try:
                    from sentence_transformers import CrossEncoder
                except ImportError as exc:  # pragma: no cover - depends on optional install
                    raise RuntimeError(
                        "Cross-Encoder reranking requires sentence-transformers. "
                        "Install requirements.txt or set ENABLE_RERANKER=false."
                    ) from exc
                _model = CrossEncoder(settings.reranker_model)
    pairs = [(query, c["text"]) for c in candidates]
    scores = _model.predict(pairs)
    if len(scores) != len(candidates):
        raise RuntimeError(
            "Cross-Encoder returned a different number of scores than candidate passages"
        )
    normalized_scores = [float(score) for score in scores]
    if not all(math.isfinite(score) for score in normalized_scores):
        raise RuntimeError("Cross-Encoder returned a non-finite relevance score")
    ranked = sorted(zip(candidates, normalized_scores), key=lambda x: x[1], reverse=True)
    return [{**c, "rerank_score": float(score)} for c, score in ranked[:top_k]]
