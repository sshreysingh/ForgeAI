"""Hybrid BM25 + TF-IDF n-gram retriever with configurable parameters."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from forgeai.ingestion import RawDocument, TextChunk, chunk_documents
from forgeai.schemas import RetrievalConfig


def _tokenize_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9][a-z0-9._-]*", text.lower())


def _tokenize_hybrid(text: str) -> list[str]:
    words = _tokenize_words(text)
    grams: list[str] = list(words)
    # Add character 4-grams on alphanumeric words to help with morphological variants
    for w in words:
        if len(w) >= 5:
            for i in range(len(w) - 3):
                grams.append(f"~{w[i:i+4]}")
    return grams


@dataclass
class RetrievedChunk:
    chunk: TextChunk
    score: float
    bm25_score: float
    tfidf_score: float


class HybridRetriever:
    """Combines BM25 exact lexical matching and TF-IDF cosine similarity."""

    def __init__(self, docs: list[RawDocument], config: RetrievalConfig) -> None:
        self.docs = docs
        self.config = config
        self.chunks: list[TextChunk] = chunk_documents(
            docs,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )
        self._word_corpus = [_tokenize_words(f"{c.filename} {c.text}") for c in self.chunks]
        self._bm25 = BM25Okapi(self._word_corpus) if self.chunks else None

        # Build lightweight TF-IDF matrix using numpy
        self._hybrid_tokens = [_tokenize_hybrid(f"{c.filename} {c.text}") for c in self.chunks]
        self._vocab: dict[str, int] = {}
        df: Counter[str] = Counter()
        for toks in self._hybrid_tokens:
            for t in set(toks):
                df[t] += 1
        n_docs = max(1, len(self.chunks))
        self._idf: dict[str, float] = {}
        for idx, (term, freq) in enumerate(df.items()):
            self._vocab[term] = idx
            self._idf[term] = math.log((n_docs + 1) / (freq + 1)) + 1.0

        self._tfidf_norms: np.ndarray = np.zeros(len(self.chunks), dtype=np.float32)
        self._doc_tfidfs: list[dict[int, float]] = []
        for i, toks in enumerate(self._hybrid_tokens):
            tf = Counter(toks)
            vec: dict[int, float] = {}
            sq = 0.0
            total = max(1, len(toks))
            for term, count in tf.items():
                tid = self._vocab[term]
                w = (1.0 + math.log(count)) * self._idf[term] / math.sqrt(total)
                vec[tid] = w
                sq += w * w
            self._doc_tfidfs.append(vec)
            self._tfidf_norms[i] = math.sqrt(sq) if sq > 0 else 1.0

    def _expand_query(self, query: str) -> str:
        """Lightweight deterministic query expansion for synonyms/abbreviations."""
        expansions: list[str] = [query]
        q_lower = query.lower()
        synonym_groups = [
            ("pto", "annual leave vacation days off"),
            ("vacation", "annual leave pto holiday"),
            ("sick", "medical leave illness doctor certificate"),
            ("remote", "work from home wfh telework hybrid"),
            ("wfh", "remote work from home hybrid"),
            ("travel", "per diem flight hotel reimbursement expense"),
            ("expense", "reimbursement receipt claim travel"),
            ("probation", "probationary trial notice period"),
            ("moq", "minimum order quantity units"),
            ("lead time", "delivery days dispatch shipping"),
            ("warranty", "guarantee defect replacement period"),
            ("part", "sku item spare component"),
            ("cost", "price fee tariff freight total"),
        ]
        for trigger, extra in synonym_groups:
            if trigger in q_lower:
                expansions.append(extra)
        return " ".join(expansions)

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        if not self.chunks or self._bm25 is None:
            return []

        k = top_k or self.config.top_k
        effective_query = self._expand_query(query) if self.config.enable_query_expansion else query
        q_words = _tokenize_words(effective_query)
        q_hybrid = _tokenize_hybrid(effective_query)

        if not q_words:
            return []

        raw_bm25 = np.maximum(np.array(self._bm25.get_scores(q_words), dtype=np.float32), 0.0)
        max_bm25 = float(np.max(raw_bm25)) if len(raw_bm25) else 0.0
        norm_bm25 = raw_bm25 / max_bm25 if max_bm25 > 1e-9 else np.zeros_like(raw_bm25)

        # Query TF-IDF vector
        q_tf = Counter(q_hybrid)
        q_vec: dict[int, float] = {}
        q_sq = 0.0
        for term, count in q_tf.items():
            if term in self._vocab:
                tid = self._vocab[term]
                w = (1.0 + math.log(count)) * self._idf[term]
                q_vec[tid] = w
                q_sq += w * w
        q_norm = math.sqrt(q_sq) if q_sq > 0 else 1.0

        tfidf_scores = np.zeros(len(self.chunks), dtype=np.float32)
        if q_vec:
            for i, d_vec in enumerate(self._doc_tfidfs):
                dot = sum(q_w * d_vec[tid] for tid, q_w in q_vec.items() if tid in d_vec)
                if dot > 0:
                    tfidf_scores[i] = dot / (q_norm * self._tfidf_norms[i])

        alpha = self.config.hybrid_alpha if max_bm25 > 1e-9 else 0.0
        combined = alpha * norm_bm25 + (1.0 - alpha) * tfidf_scores
        ranked_indices = np.argsort(-combined)

        results: list[RetrievedChunk] = []
        for idx in ranked_indices[:k]:
            score = float(combined[idx])
            if score < self.config.min_score:
                continue
            results.append(
                RetrievedChunk(
                    chunk=self.chunks[int(idx)],
                    score=round(score, 4),
                    bm25_score=round(float(norm_bm25[idx]), 4),
                    tfidf_score=round(float(tfidf_scores[idx]), 4),
                )
            )
        return results
