"""
BM25 Retriever untuk Hybrid Search.

BM25 (Best Matching 25) adalah algoritma ranking berbasis keyword/term-frequency.
Sangat efektif untuk istilah teknis exact-match (misal: "Vibrio", "biofloc", "FCR")
yang kadang terlewat oleh semantic search (FAISS).

Dependency: pip install rank-bm25
"""

import logging
import json
import re
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
from rank_bm25 import BM25Okapi
from config import INDEX_DIR

logger = logging.getLogger("EdgeStudy.BM25")


class BM25Retriever:
    """BM25 keyword-based retriever, disimpan ke disk untuk lazy loading."""

    def __init__(self):
        self._bm25: Optional[BM25Okapi] = None
        self._tokenized_corpus: List[List[str]] = []
        self._chunks: List[str] = []
        self._metadata: List[dict] = []

    # -- Tokenization ---------------------------------------------------

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """
        Simple whitespace tokenizer + lowercase + punctuation removal.
        Bilingual stopwords (EN + ID) untuk domain akuakultur.
        """
        text = text.lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        tokens = text.strip().split()

        stopwords = {
            # English
            'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
            'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
            'would', 'could', 'should', 'may', 'might', 'can', 'shall',
            'of', 'in', 'to', 'for', 'with', 'on', 'at', 'from', 'by',
            'and', 'or', 'but', 'not', 'no', 'if', 'then', 'than',
            'that', 'this', 'it', 'its', 'as', 'so',
            # Indonesian
            'yang', 'dan', 'di', 'ke', 'dari', 'pada', 'untuk', 'dengan',
            'adalah', 'ini', 'itu', 'akan', 'telah', 'sudah', 'juga',
            'atau', 'tidak', 'bukan', 'oleh', 'dalam', 'sebagai',
        }
        return [t for t in tokens if t not in stopwords and len(t) > 1]

    # -- Index Building -------------------------------------------------

    def build_index(self, chunks: List[str], metadata: List[dict]) -> None:
        """Build BM25 index dari chunks (dipanggil dari RAGPipeline.build_index)."""
        self._chunks = chunks
        self._metadata = metadata
        self._tokenized_corpus = [self._tokenize(chunk) for chunk in chunks]

        if self._tokenized_corpus:
            self._bm25 = BM25Okapi(self._tokenized_corpus)
            logger.info("BM25 index built with %d documents.", len(chunks))
        else:
            self._bm25 = None
            logger.warning("BM25 index is empty.")

        self._save_bm25_data()

    def _save_bm25_data(self) -> None:
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        save_path = INDEX_DIR / "bm25_data.json"
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump({"tokenized_corpus": self._tokenized_corpus}, f, ensure_ascii=False)
        logger.info("BM25 data saved to %s", save_path)

    def _load_bm25_data(self) -> bool:
        bm25_path = INDEX_DIR / "bm25_data.json"
        store_path = INDEX_DIR / "doc_store.json"

        if not bm25_path.exists() or not store_path.exists():
            return False

        try:
            with open(bm25_path, "r", encoding="utf-8") as f:
                bm25_data = json.load(f)
            with open(store_path, "r", encoding="utf-8") as f:
                store_data = json.load(f)

            self._tokenized_corpus = bm25_data["tokenized_corpus"]
            self._chunks = store_data.get("chunks", [])
            self._metadata = store_data.get("metadata", [])

            if self._tokenized_corpus:
                self._bm25 = BM25Okapi(self._tokenized_corpus)
                logger.info("BM25 index loaded from disk (%d docs).", len(self._chunks))
                return True
            return False

        except Exception as e:
            logger.error("Failed to load BM25 data: %s", e)
            return False

    # -- Retrieval ------------------------------------------------------

    def retrieve(self, query: str, top_k: int = 10) -> List[Tuple[str, str, float, dict]]:
        """
        Retrieve top-k chunks berdasarkan BM25 score.
        Returns: List of (chunk_text, source, bm25_score_normalized, metadata)
        """
        if self._bm25 is None:
            if not self._load_bm25_data():
                logger.warning("BM25 index not available.")
                return []

        if not self._tokenized_corpus:
            return []

        tokenized_query = self._tokenize(query)
        if not tokenized_query:
            return []

        raw_scores = self._bm25.get_scores(tokenized_query)
        max_score = max(raw_scores) if max(raw_scores) > 0 else 1.0
        normalized_scores = raw_scores / max_score

        top_indices = np.argsort(normalized_scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            score = float(normalized_scores[idx])
            if score <= 0:
                continue
            if idx < len(self._metadata):
                item = self._metadata[idx]
                results.append((
                    item.get("text", self._chunks[idx]),
                    item.get("source", "unknown"),
                    score,
                    item,
                ))
        return results