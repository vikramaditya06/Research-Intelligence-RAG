from app.services.llm import generate_json, generate


def rewrite_queries(question: str, multi_query: bool = True):
    """Generate unique alternative retrieval queries.

    Exceptions intentionally propagate to the pipeline orchestrator, which
    falls back to the original question and records the fallback in its stage
    status. This avoids reporting a failed rewrite as a successful stage.
    """
    if not multi_query:
        return [question]

    data = generate_json(
        (
            "Generate exactly 3 alternative search queries for this "
            "research question. Preserve technical terms. "
            "Return JSON with key 'queries' containing an array of strings.\n"
            f"Question: {question}"
        ),
        system="You generate concise retrieval queries. Return JSON only.",
    )

    queries = data.get("queries", [])
    if not isinstance(queries, list):
        return [question]

    clean = []
    seen = {question.strip().casefold()}
    for item in queries:
        if not isinstance(item, str):
            continue
        candidate = item.strip()
        key = candidate.casefold()
        if candidate and key not in seen:
            clean.append(candidate)
            seen.add(key)
        if len(clean) == 3:
            break
    return [question] + clean


def hyde_query(question: str):
    """
    HyDE is also optional. The caller already handles failures and can
    continue without the hypothetical query.
    """
    return generate(
        "Write a short hypothetical technical passage that could answer "
        "this research question. It will be embedded for retrieval only, "
        "not used as evidence.\n"
        f"Question: {question}"
    )