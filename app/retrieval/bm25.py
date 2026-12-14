import math
import re


_TOKEN_RE = re.compile(
    r"(?<!\w)(?:c\+\+\d*|c#|\.net|[a-z0-9_]+(?:[./-][a-z0-9_]+)*)(?!\w)",
    re.IGNORECASE,
)


def tokenize(text: str) -> list[str]:
    """Tokenize technical text while preserving common programming tokens.

    The default ``\\w+`` tokenizer turns C++, C#, .NET, REST/HTTP identifiers,
    and hyphenated model names into unhelpful fragments. Keep the full token
    and, for compound identifiers, add useful component tokens as well.
    """
    output = []
    for match in _TOKEN_RE.finditer(str(text or "").casefold()):
        token = match.group(0)
        output.append(token)
        if any(separator in token for separator in ("-", "/", ".")) and not token.startswith("."):
            output.extend(part for part in re.split(r"[-/.]", token) if len(part) > 1)
    return output

try:
    from rank_bm25 import BM25Okapi
except ImportError:  # pragma: no cover - exercised only in dependency-light environments
    BM25Okapi = None


class _FallbackBM25:
    """Small dependency-free BM25 implementation used only when rank-bm25 is absent."""

    def __init__(self, corpus):
        self.corpus = corpus
        self.n = len(corpus)
        self.avgdl = sum(map(len, corpus)) / self.n if self.n else 0.0
        self.k1 = 1.5
        self.b = 0.75
        df = {}
        for tokens in corpus:
            for token in set(tokens):
                df[token] = df.get(token, 0) + 1
        self.idf = {
            token: math.log(1.0 + (self.n - freq + 0.5) / (freq + 0.5))
            for token, freq in df.items()
        }

    def get_scores(self, query_tokens):
        scores = []
        for tokens in self.corpus:
            tf = {}
            for token in tokens:
                tf[token] = tf.get(token, 0) + 1
            dl = len(tokens)
            score = 0.0
            for token in query_tokens:
                if token not in tf:
                    continue
                freq = tf[token]
                denom = freq + self.k1 * (1 - self.b + self.b * dl / self.avgdl) if self.avgdl else freq + self.k1
                score += self.idf.get(token, 0.0) * (freq * (self.k1 + 1)) / denom
            scores.append(score)
        return scores


class BM25Index:
    def __init__(self):
        self.rows = []
        self.bm25 = None

    def build(self, rows):
        self.rows = list(rows)
        tokenized = [tokenize(str(r[1])) for r in self.rows]
        if not tokenized:
            self.bm25 = None
        elif BM25Okapi is not None:
            self.bm25 = BM25Okapi(tokenized)
        else:
            self.bm25 = _FallbackBM25(tokenized)

    def search_scored(self, query, k=12, document_ids=None):
        """Return matching rows with their BM25 score and one-based rank."""
        if not self.bm25 or k <= 0:
            return []
        # An empty list means explicitly search no documents; only None means unfiltered.
        allowed = set(document_ids) if document_ids is not None else None
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))
        out = []
        for i in order:
            score = float(scores[i])
            # A zero-score document contains none of the query terms. Returning
            # those rows would manufacture lexical candidates and add noise to
            # hybrid fusion even though BM25 found no lexical match.
            if not math.isfinite(score) or score <= 0:
                continue
            row = self.rows[i]
            if allowed is not None and row[2] not in allowed:
                continue
            out.append((tuple(row), score, len(out) + 1))
            if len(out) >= k:
                break
        return out

    def search(self, query, k=12, document_ids=None):
        """Backward-compatible row-only BM25 search."""
        return [row for row, _score, _rank in self.search_scored(query, k, document_ids)]
