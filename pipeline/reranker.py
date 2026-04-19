"""
Cross-Encoder Reranker.

Setelah hybrid retrieval (FAISS + BM25), reranker menilai ulang setiap
(query, chunk) pair menggunakan cross-encoder. Jauh lebih akurat daripada
bi-encoder karena melihat query dan dokumen secara bersamaan.

Model: cross-encoder/ms-marco-MiniLM-L-6-v2 (~80MB, cocok edge device)

Dependency: pip install sentence-transformers
"""

import logging
import numpy as np
from typing import List, Tuple

from config import RERANKER_ENABLED, RERANKER_MODEL_ID, RERANKER_MIN_SCORE, FINAL_TOP_K

logger = logging.getLogger("EdgeStudy.Reranker")


class CrossEncoderReranker:
    """Rerank retrieved chunks menggunakan cross-encoder model."""

    def __init__(self):
        self._model = None
        self._enabled = RERANKER_ENABLED

    @property
    def enabled(self) -> bool:
        return self._enabled

    def _load_model(self):
        if self._model is not None:
            return
        try:
            from sentence_transformers import CrossEncoder
            logger.info("Loading cross-encoder reranker: %s ...", RERANKER_MODEL_ID)
            self._model = CrossEncoder(RERANKER_MODEL_ID, max_length=512, device="cpu")
            logger.info("Reranker loaded successfully.")
        except ImportError:
            logger.error("sentence-transformers not installed.")
            self._enabled = False
        except Exception as e:
            logger.error("Failed to load reranker: %s", e)
            self._enabled = False

    def rerank(
        self,
        query: str,
        candidates: List[Tuple[str, str, float, dict]],
        top_k: int = FINAL_TOP_K,
    ) -> List[Tuple[str, str, float, dict, float]]:
        """
        Rerank candidates berdasarkan cross-encoder score.

        Args:
            query: User question
            candidates: List of (chunk_text, source, hybrid_score, metadata)
            top_k: Final result count

        Returns:
            List of (chunk_text, source, hybrid_score, metadata, reranker_score)
            Sorted by reranker_score descending.
        """
        if not self._enabled or not candidates:
            return [
                (text, src, score, meta, score)
                for text, src, score, meta in candidates[:top_k]
            ]

        self._load_model()

        if self._model is None:
            return [
                (text, src, score, meta, score)
                for text, src, score, meta in candidates[:top_k]
            ]

        pairs = [(query, cand[0]) for cand in candidates]

        try:
            raw_scores = self._model.predict(pairs, show_progress_bar=False)
            reranker_scores = 1.0 / (1.0 + np.exp(-np.array(raw_scores)))  # sigmoid

            scored = []
            for i, (text, src, hybrid_score, meta) in enumerate(candidates):
                rr_score = float(reranker_scores[i])
                scored.append((text, src, hybrid_score, meta, rr_score))

            scored.sort(key=lambda x: x[4], reverse=True)
            scored = [c for c in scored if c[4] >= RERANKER_MIN_SCORE]

            logger.info(
                "Reranked %d -> %d passed threshold. Top score=%.3f",
                len(candidates), len(scored),
                scored[0][4] if scored else 0.0,
            )
            return scored[:top_k]

        except Exception as e:
            logger.error("Reranking failed: %s. Fallback to hybrid scores.", e)
            return [
                (text, src, score, meta, score)
                for text, src, score, meta in candidates[:top_k]
            ]