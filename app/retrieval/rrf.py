def reciprocal_rank_fusion(*ranked_lists, k=60):
    """Fuse ranked result lists using reciprocal rank fusion.

    A candidate contributes at most once per input ranking. Original rank
    positions are retained when duplicate IDs appear, matching the supplied
    rank positions rather than artificially promoting later candidates.
    """
    if k <= 0:
        raise ValueError("RRF k must be greater than zero")

    scores = {}
    payload = {}
    for ranked in ranked_lists:
        seen_in_list = set()
        for rank, item in enumerate(ranked, start=1):
            item_id = item[0]
            if item_id in seen_in_list:
                continue
            seen_in_list.add(item_id)
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
            if item_id not in payload:
                payload[item_id] = item[2]
    ordered = sorted(scores, key=lambda item_id: (-scores[item_id], item_id))
    return [(item_id, scores[item_id], payload[item_id]) for item_id in ordered]
