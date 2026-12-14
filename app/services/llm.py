import json
import math
import time
from collections import OrderedDict
from threading import RLock

from openai import (
    OpenAI,
    BadRequestError,
    RateLimitError,
    APIConnectionError,
    APITimeoutError,
)

from app.core.config import settings


# Repeated research questions are common during iteration. Cache query vectors
# in memory for one hour so asking the same question again does not consume a
# second embedding request. The model/dimension are part of the cache key.
_QUERY_EMBED_CACHE_MAXSIZE = 256
_QUERY_EMBED_CACHE_TTL_SECONDS = 3600
_QUERY_EMBED_CACHE = OrderedDict()
_QUERY_EMBED_CACHE_LOCK = RLock()
_QUERY_EMBED_CACHE_HITS = 0
_QUERY_EMBED_CACHE_MISSES = 0


class ProviderQuotaExhausted(RuntimeError):
    """A hard provider quota (for example, daily free-tier quota) is exhausted."""


class ProviderTemporaryUnavailable(RuntimeError):
    """A provider stayed unavailable after the bounded retry policy."""


def _is_daily_quota_exhaustion(exc: Exception) -> bool:
    """Recognize non-recoverable daily/project quota responses.

    RPM throttles may recover after a short delay; a per-day quota cannot.
    Never spend more requests retrying an explicit daily quota exhaustion.
    """
    message = str(exc).casefold()
    markers = (
        "per day limit exceeded",
        "requests per day",
        "daily quota",
        "daily limit exceeded",
        "generaterequestsperdayperproject",
        "quota exceeded for metric",
    )
    return any(marker in message for marker in markers) and (
        "quota" in message or "per day" in message or "requests per day" in message
    )


def client():
    """Create a reusable OpenAI-compatible chat/embedding client."""
    kwargs = {"api_key": settings.api_key}
    if settings.openai_base_url:
        kwargs["base_url"] = settings.openai_base_url
    elif settings.gemini_api_key and not settings.openai_api_key:
        # Official Gemini OpenAI-compatibility endpoint. The native Gemini SDK
        # is used separately for dimensionality-aware embedding requests.
        kwargs["base_url"] = "https://generativelanguage.googleapis.com/v1beta/openai/"
    # Disable SDK-internal retries: this project owns one bounded retry policy.
    # This avoids multiplying SDK retries by application retries during outages.
    return OpenAI(**kwargs, timeout=settings.llm_timeout_seconds, max_retries=0)


def _gemini_embedding_model_name() -> str:
    return settings.embedding_model.lower().rsplit("/", 1)[-1]


def _uses_native_gemini_embeddings() -> bool:
    model = _gemini_embedding_model_name()
    if not (settings.gemini_api_key and not settings.openai_api_key):
        return False
    if model == "gemini-embedding-001" or model.startswith("gemini-embedding-2"):
        return True
    if model.startswith("gemini-embedding-"):
        raise ValueError(
            f"Unsupported Gemini embedding model {model!r}; use "
            "gemini-embedding-001 or gemini-embedding-2."
        )
    return False


def _is_gemini_embedding_2() -> bool:
    return _gemini_embedding_model_name().startswith("gemini-embedding-2")


def _format_gemini_embedding_2_input(text: str, task_type: str) -> str:
    """Apply Google's text-only retrieval prefixes for Gemini Embedding 2."""
    if task_type == "RETRIEVAL_DOCUMENT":
        return f"title: none | text: {text}"
    if task_type == "RETRIEVAL_QUERY":
        return f"task: search result | query: {text}"
    raise ValueError(
        "Gemini Embedding 2 supports RETRIEVAL_DOCUMENT and RETRIEVAL_QUERY "
        "formatting in this RAG application"
    )


def _new_embedding_client():
    if _uses_native_gemini_embeddings():
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "Native Gemini embeddings require google-genai. Install requirements.txt."
            ) from exc
        http_options = types.HttpOptions(timeout=settings.llm_timeout_seconds * 1000)
        return genai.Client(
            api_key=settings.gemini_api_key,
            http_options=http_options,
        )
    return client()


def _is_transient_provider_error(exc: Exception) -> bool:
    """Identify retryable provider failures without retrying permanent errors.

    OpenAI-compatible SDKs expose typed exceptions, while the native Google
    GenAI SDK exposes APIError.code. Network libraries may also surface their
    own timeout/transport exception types. Only transient conditions are
    retried; authentication, validation and other 4xx failures fail directly.
    """
    if isinstance(exc, (RateLimitError, APIConnectionError, APITimeoutError)):
        return True
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True

    # httpx is a dependency of the application stack and is used by provider
    # SDK transports. Keep the import optional for isolated unit-test contexts.
    try:
        import httpx
        if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
            return True
    except ImportError:  # pragma: no cover - httpx is normally installed
        pass

    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(exc, "code", None)
    if status is None:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
    try:
        return int(status) in {408, 425, 429, 500, 502, 503, 504}
    except (TypeError, ValueError):
        return False


def _with_retry(operation, attempts=None):
    """Run a provider call with bounded retries and quota-aware fast failure."""
    attempts = settings.llm_max_attempts if attempts is None else attempts
    if attempts <= 0:
        raise ValueError("attempts must be positive")
    for attempt in range(attempts):
        try:
            return operation()
        except BadRequestError:
            raise
        except Exception as exc:
            if _is_daily_quota_exhaustion(exc):
                raise ProviderQuotaExhausted(
                    "Gemini daily/project quota is exhausted. Keep your configured model; "
                    "wait for its quota reset or check Google AI Studio rate limits. "
                    "The request was not retried because daily quotas do not recover with short retries."
                ) from exc
            if not _is_transient_provider_error(exc):
                raise
            if attempt == attempts - 1:
                raise ProviderTemporaryUnavailable(
                    f"AI provider remained unavailable after {attempts} bounded attempt(s): "
                    f"{type(exc).__name__}"
                ) from exc
            time.sleep(min(2 ** attempt, 2))
    raise RuntimeError("unreachable")


def _validate_embedding_vectors(vectors, expected_count: int) -> list[list[float]]:
    if len(vectors) != expected_count:
        raise RuntimeError(
            "Embedding response count does not match input batch "
            f"({len(vectors)} != {expected_count})"
        )

    validated = []
    expected_dimension = settings.embedding_dimension
    for vector in vectors:
        values = [float(value) for value in vector]
        if len(values) != expected_dimension:
            raise RuntimeError(
                f"Embedding dimension mismatch: expected {expected_dimension}, got {len(values)}. "
                "Vectors are never truncated or padded to fit the database schema."
            )
        if not all(math.isfinite(value) for value in values):
            raise RuntimeError("Embedding contains non-finite values")
        if not any(value != 0.0 for value in values):
            raise RuntimeError("Embedding vector has zero magnitude")
        validated.append(values)
    return validated


def _embed_batch(api_client, batch: list[str], task_type: str) -> list[list[float]]:
    if _uses_native_gemini_embeddings():
        from google.genai import types

        config_kwargs = {"output_dimensionality": settings.embedding_dimension}
        if _is_gemini_embedding_2():
            # Embedding 2 aggregates raw multiple parts into one vector. Wrap
            # each input in its own Content object to receive one vector per
            # chunk, and add the documented asymmetric retrieval prefixes.
            contents = [
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(
                        text=_format_gemini_embedding_2_input(item, task_type)
                    )],
                )
                for item in batch
            ]
        else:
            # Gemini Embedding 001 supports list-of-string input and task_type.
            config_kwargs["task_type"] = task_type
            contents = batch

        config = types.EmbedContentConfig(**config_kwargs)
        response = _with_retry(
            lambda: api_client.models.embed_content(
                model=settings.embedding_model,
                contents=contents,
                config=config,
            )
        )
        vectors = [item.values for item in (response.embeddings or [])]
        return _validate_embedding_vectors(vectors, len(batch))

    response = _with_retry(
        lambda: api_client.embeddings.create(
            model=settings.embedding_model,
            input=batch,
        )
    )
    data = list(response.data)
    indices = [item.index for item in data]
    if data and all(index is not None for index in indices):
        if sorted(indices) != list(range(len(batch))):
            raise RuntimeError("Embedding response indexes are missing, duplicated, or out of range")
        data.sort(key=lambda item: item.index)
    elif any(index is not None for index in indices):
        raise RuntimeError("Embedding response contains partially missing indexes")

    vectors = [item.embedding for item in data]
    return _validate_embedding_vectors(vectors, len(batch))


def embed_batches(
    texts,
    batch_size: int | None = None,
    task_type: str = "RETRIEVAL_DOCUMENT",
):
    """Yield bounded embedding batches in input order.

    For Gemini Embedding 001, the native SDK requests the exact configured
    output dimensionality and uses different task types for documents/queries.
    OpenAI-compatible models must return the schema's exact vector size.
    """
    if not settings.api_key:
        raise RuntimeError("OPENAI_API_KEY or GEMINI_API_KEY is not configured")

    size = settings.embedding_batch_size if batch_size is None else batch_size
    if size <= 0:
        raise ValueError("batch size must be positive")

    api_client = _new_embedding_client()
    batch = []
    for text in texts:
        batch.append(text)
        if len(batch) >= size:
            yield _embed_batch(api_client, batch, task_type)
            batch = []
    if batch:
        yield _embed_batch(api_client, batch, task_type)


def query_embedding_cache_info() -> dict:
    """Return process-local cache counters for observability and tests."""
    with _QUERY_EMBED_CACHE_LOCK:
        return {
            "size": len(_QUERY_EMBED_CACHE),
            "max_size": _QUERY_EMBED_CACHE_MAXSIZE,
            "ttl_seconds": _QUERY_EMBED_CACHE_TTL_SECONDS,
            "hits": _QUERY_EMBED_CACHE_HITS,
            "misses": _QUERY_EMBED_CACHE_MISSES,
        }


def clear_query_embedding_cache() -> None:
    """Clear query vectors (useful when changing embedding configuration)."""
    global _QUERY_EMBED_CACHE_HITS, _QUERY_EMBED_CACHE_MISSES
    with _QUERY_EMBED_CACHE_LOCK:
        _QUERY_EMBED_CACHE.clear()
        _QUERY_EMBED_CACHE_HITS = 0
        _QUERY_EMBED_CACHE_MISSES = 0


def embed(texts: list[str], task_type: str = "RETRIEVAL_QUERY") -> list[list[float]]:
    if not texts:
        return []
    if task_type != "RETRIEVAL_QUERY":
        return [
            vector
            for batch in embed_batches(texts, task_type=task_type)
            for vector in batch
        ]

    global _QUERY_EMBED_CACHE_HITS, _QUERY_EMBED_CACHE_MISSES
    now = time.monotonic()
    model_key = (settings.embedding_model, settings.embedding_dimension, task_type)
    resolved: dict[str, list[float]] = {}
    missing: list[str] = []
    missing_set = set()
    with _QUERY_EMBED_CACHE_LOCK:
        expired_keys = [
            key for key, (created_at, _vector) in _QUERY_EMBED_CACHE.items()
            if now - created_at >= _QUERY_EMBED_CACHE_TTL_SECONDS
        ]
        for key in expired_keys:
            _QUERY_EMBED_CACHE.pop(key, None)
        for raw_text in texts:
            query_text = str(raw_text)
            key = (*model_key, query_text)
            entry = _QUERY_EMBED_CACHE.get(key)
            if entry is not None:
                _QUERY_EMBED_CACHE.move_to_end(key)
                resolved[query_text] = list(entry[1])
                _QUERY_EMBED_CACHE_HITS += 1
            else:
                if query_text not in missing_set:
                    _QUERY_EMBED_CACHE_MISSES += 1
                    missing.append(query_text)
                    missing_set.add(query_text)

    if missing:
        fetched = [
            vector
            for batch in embed_batches(missing, task_type=task_type)
            for vector in batch
        ]
        if len(fetched) != len(missing):
            raise RuntimeError("Query embedding count does not match the number of cache misses")
        with _QUERY_EMBED_CACHE_LOCK:
            for query_text, vector in zip(missing, fetched):
                key = (*model_key, query_text)
                frozen = tuple(float(value) for value in vector)
                _QUERY_EMBED_CACHE[key] = (time.monotonic(), frozen)
                _QUERY_EMBED_CACHE.move_to_end(key)
                resolved[query_text] = list(frozen)
            while len(_QUERY_EMBED_CACHE) > _QUERY_EMBED_CACHE_MAXSIZE:
                _QUERY_EMBED_CACHE.popitem(last=False)

    return [list(resolved[str(text)]) for text in texts]


def generate(prompt: str, system: str | None = None) -> str:
    if not settings.api_key:
        raise RuntimeError("OPENAI_API_KEY or GEMINI_API_KEY is not configured")

    api_client = client()

    response = _with_retry(
        lambda: api_client.chat.completions.create(
            model=settings.llm_model,
            messages=[
                {
                    "role": "system",
                    "content": system
                    or "You are a rigorous research assistant.",
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
        )
    )

    return response.choices[0].message.content or ""


def _response_format_unsupported(exc: BadRequestError) -> bool:
    """Return True only for errors indicating JSON response-format incompatibility."""

    message = str(exc).lower()

    return (
        "response_format" in message
        or "json_object" in message
        or (
            "json mode" in message
            and (
                "support" in message
                or "unsupported" in message
            )
        )
        or (
            "structured output" in message
            and (
                "support" in message
                or "unsupported" in message
            )
        )
    )


def generate_json(
    prompt: str,
    system: str | None = None,
) -> dict:
    if not settings.api_key:
        raise RuntimeError("OPENAI_API_KEY or GEMINI_API_KEY is not configured")

    api_client = client()

    # First try the OpenAI-compatible JSON-object mode.
    try:
        response = _with_retry(
            lambda: api_client.chat.completions.create(
                model=settings.llm_model,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "system",
                        "content": system or "Return valid JSON only.",
                    },
                    {
                        "role": "user",
                        "content": prompt,
                    },
                ],
            )
        )

        text = response.choices[0].message.content or "{}"

    except BadRequestError as exc:
        if not _response_format_unsupported(exc):
            raise
        # Gemini's OpenAI-compatible layer can differ from OpenAI on
        # response-format details. Fall back to plain text generation
        # and parse the JSON ourselves.
        text = generate(
            prompt + "\nReturn ONLY a valid JSON object. No markdown.",
            system=system,
        )

    # Remove accidental markdown fences.
    text = text.strip()

    if text.startswith("```"):
        lines = text.splitlines()

        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]

        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]

        text = "\n".join(lines).strip()

        if text.lower().startswith("json"):
            text = text[4:].lstrip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"LLM returned invalid JSON: {text[:500]}"
        ) from exc

    if not isinstance(data, dict):
        raise ValueError("LLM JSON response must be an object")

    return data