"""Pluggable retriever interface and offline HybridRetriever (BM25 + TF-IDF + symbol match)."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Protocol

import numpy as np

from codeqa.models import Chunk, RetrievalResult

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)

_DEF_INTENT_WORDS = frozenset(
    {"where", "defined", "definition", "define", "locate", "find", "class", "function", "method"}
)

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*")
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def tokenize(text: str) -> list[str]:
    """Tokenize code and prose into normalized terms preserving whole identifiers and sub-parts."""
    tokens: list[str] = []
    for raw in re.findall(r"[A-Za-z0-9_]+", text):
        lower_raw = raw.lower()
        if lower_raw in _STOPWORDS:
            continue
        tokens.append(lower_raw)
        # Split snake_case and CamelCase into sub-tokens
        for snake_part in raw.split("_"):
            if not snake_part:
                continue
            for camel_part in _CAMEL_SPLIT_RE.split(snake_part):
                sub = camel_part.lower()
                if sub and sub != lower_raw and sub not in _STOPWORDS:
                    tokens.append(sub)
    return tokens


def extract_query_identifiers(query: str) -> list[str]:
    """Extract identifier-like strings from a user query in lowercase."""
    found: list[str] = []
    for match in _IDENT_RE.findall(query):
        cleaned = match.strip(".")
        if cleaned and cleaned.lower() not in _STOPWORDS:
            found.append(cleaned.lower())
    return list(dict.fromkeys(found))


class Retriever(Protocol):
    """Protocol for pluggable chunk retrievers."""

    def retrieve(
        self, query: str, top_k: int = 5, min_score: float = 0.0
    ) -> list[RetrievalResult]:
        """Return top-k matching chunks ordered by descending relevance score."""
        ...


class HybridRetriever:
    """Offline retriever combining BM25, NumPy TF-IDF cosine similarity, and symbol matching."""

    def __init__(
        self,
        chunks: list[Chunk],
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
    ) -> None:
        self._chunks = list(chunks)
        self._k1 = bm25_k1
        self._b = bm25_b

        self._doc_tokens: list[list[str]] = []
        self._doc_tf: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._df: Counter[str] = Counter()
        self._vocab: dict[str, int] = {}
        self._tfidf_matrix: np.ndarray | None = None

        self._build_index()

    def _chunk_text(self, chunk: Chunk) -> str:
        return "\n".join(
            part
            for part in (
                chunk.qualified_name,
                chunk.symbol,
                chunk.signature,
                chunk.docstring,
                chunk.file_path,
                chunk.content,
            )
            if part
        )

    def _build_index(self) -> None:
        n_docs = len(self._chunks)
        if n_docs == 0:
            self._avg_len = 0.0
            return

        for chunk in self._chunks:
            toks = tokenize(self._chunk_text(chunk))
            tf = Counter(toks)
            self._doc_tokens.append(toks)
            self._doc_tf.append(tf)
            self._doc_lens.append(len(toks))
            for term in tf:
                self._df[term] += 1

        self._avg_len = sum(self._doc_lens) / max(n_docs, 1)
        terms = sorted(self._df.keys())
        self._vocab = {term: idx for idx, term in enumerate(terms)}
        n_vocab = len(terms)
        if n_vocab == 0:
            self._tfidf_matrix = np.zeros((n_docs, 0), dtype=np.float64)
            return

        idf_vec = np.array(
            [math.log((n_docs + 1) / (self._df[t] + 1)) + 1.0 for t in terms],
            dtype=np.float64,
        )
        mat = np.zeros((n_docs, n_vocab), dtype=np.float64)
        for doc_idx, tf in enumerate(self._doc_tf):
            for term, count in tf.items():
                col = self._vocab[term]
                mat[doc_idx, col] = (1.0 + math.log(count)) * idf_vec[col]
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        self._tfidf_matrix = mat / norms
        self._idf_vec = idf_vec

    def _bm25_scores(self, query_tokens: list[str]) -> np.ndarray:
        n_docs = len(self._chunks)
        scores = np.zeros(n_docs, dtype=np.float64)
        if n_docs == 0 or not query_tokens or self._avg_len == 0.0:
            return scores

        unique_q = set(query_tokens)
        for term in unique_q:
            df = self._df.get(term, 0)
            if df == 0:
                continue
            idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            for idx, tf in enumerate(self._doc_tf):
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                doc_len = self._doc_lens[idx]
                denom = freq + self._k1 * (1.0 - self._b + self._b * (doc_len / self._avg_len))
                scores[idx] += idf * ((freq * (self._k1 + 1.0)) / denom)
        return scores

    def _tfidf_scores(self, query_tokens: list[str]) -> np.ndarray:
        n_docs = len(self._chunks)
        if (
            n_docs == 0
            or self._tfidf_matrix is None
            or self._tfidf_matrix.shape[1] == 0
            or not query_tokens
        ):
            return np.zeros(n_docs, dtype=np.float64)

        q_tf = Counter(query_tokens)
        q_vec = np.zeros(self._tfidf_matrix.shape[1], dtype=np.float64)
        for term, count in q_tf.items():
            col = self._vocab.get(term)
            if col is not None:
                q_vec[col] = (1.0 + math.log(count)) * self._idf_vec[col]
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm == 0.0:
            return np.zeros(n_docs, dtype=np.float64)
        q_vec /= q_norm
        return np.clip(self._tfidf_matrix @ q_vec, 0.0, 1.0)

    def _symbol_score(self, chunk: Chunk, query_idents: list[str], has_def_intent: bool) -> float:
        if chunk.kind in {"module", "text"}:
            return 0.0
        sym = chunk.symbol.lower()
        qname = chunk.qualified_name.lower()
        sym_parts = set(tokenize(chunk.qualified_name))
        score = 0.0

        for ident in query_idents:
            if ident in (qname, sym):
                score += 2.5 if has_def_intent else 1.8
            elif qname.endswith(f".{ident}"):
                score += 2.0 if has_def_intent else 1.5
            elif ident in sym_parts:
                score += 0.45

        return score

    def retrieve(
        self, query: str, top_k: int = 5, min_score: float = 0.0
    ) -> list[RetrievalResult]:
        """Rank chunks using bounded BM25 + TF-IDF cosine + symbol matching."""
        if top_k <= 0 or not self._chunks or not query.strip():
            return []

        query_tokens = tokenize(query)
        query_idents = extract_query_identifiers(query)
        raw_words = set(re.findall(r"[A-Za-z0-9_]+", query.lower()))
        has_def_intent = bool(raw_words & _DEF_INTENT_WORDS)

        if not query_tokens and not query_idents:
            return []

        bm25_raw = self._bm25_scores(query_tokens)
        tfidf_raw = self._tfidf_scores(query_tokens)

        results: list[RetrievalResult] = []
        for idx, chunk in enumerate(self._chunks):
            bm25_val = float(bm25_raw[idx])
            bm25_norm = bm25_val / (bm25_val + 2.0) if bm25_val > 0.0 else 0.0
            tfidf_val = float(tfidf_raw[idx])
            sym_val = self._symbol_score(chunk, query_idents, has_def_intent)
            combined = (0.45 * bm25_norm) + (0.35 * tfidf_val) + sym_val

            if combined <= 0.0 or combined < min_score:
                continue
            results.append(
                RetrievalResult(
                    chunk=chunk,
                    score=round(combined, 6),
                    bm25_score=round(bm25_norm, 6),
                    tfidf_score=round(tfidf_val, 6),
                    symbol_score=round(sym_val, 6),
                )
            )

        results.sort(
            key=lambda r: (
                -r.score,
                r.chunk.kind in {"module", "text"},
                r.chunk.file_path,
                r.chunk.start_line,
            )
        )
        return results[:top_k]
