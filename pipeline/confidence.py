"""
Confidence Scoring Module.

Menghitung confidence score gabungan dari beberapa sinyal:
  1. Reranker score (cross-encoder relevance)
  2. Coverage score (seberapa banyak query terms ada di context)
  3. Consistency score (agreement antar retrieved chunks)

Output: confidence level (HIGH/MEDIUM/LOW) + penjelasan untuk user.
"""

import re
import logging
from typing import List, Tuple
from dataclasses import dataclass

from config import CONFIDENCE_HIGH, CONFIDENCE_MEDIUM

logger = logging.getLogger("EdgeStudy.Confidence")


@dataclass
class ConfidenceResult:
    """Hasil analisis confidence."""
    level: str              # "HIGH", "MEDIUM", "LOW"
    overall_score: float    # 0.0 - 1.0
    reranker_score: float
    coverage_score: float
    consistency_score: float
    explanation: str
    source_count: int
    sources: List[str]

    def to_display_string(self) -> str:
        """Format untuk ditampilkan ke user di Gradio/console."""
        emoji = {"HIGH": "🟢", "MEDIUM": "🟡", "LOW": "🔴"}.get(self.level, "⚪")
        lines = [
            f"{emoji} Confidence: {self.level} ({self.overall_score:.0%})",
            f"   Relevance: {self.reranker_score:.0%} | "
            f"Coverage: {self.coverage_score:.0%} | "
            f"Consistency: {self.consistency_score:.0%}",
            f"   Sources ({self.source_count}): {', '.join(self.sources)}",
        ]
        if self.level == "LOW":
            lines.append(
                "   ⚠️  Low confidence — answer may be incomplete or inaccurate."
            )
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "level": self.level,
            "overall_score": round(self.overall_score, 4),
            "reranker_score": round(self.reranker_score, 4),
            "coverage_score": round(self.coverage_score, 4),
            "consistency_score": round(self.consistency_score, 4),
            "explanation": self.explanation,
            "source_count": self.source_count,
            "sources": self.sources,
        }


class ConfidenceScorer:
    """
    Multi-signal confidence scorer.

    Weights:
      - reranker: 0.50 (cross-encoder relevance — paling penting)
      - coverage: 0.25 (query term coverage)
      - consistency: 0.25 (chunk agreement)
    """

    def __init__(self, rw=0.50, cw=0.25, sw=0.25):
        self.rw, self.cw, self.sw = rw, cw, sw

    def compute(
        self,
        query: str,
        results: List[Tuple[str, str, float, dict, float]],
    ) -> ConfidenceResult:
        """
        Args:
            query: Pertanyaan user
            results: List of (chunk_text, source, hybrid_score, metadata, reranker_score)
        """
        if not results:
            return ConfidenceResult(
                level="LOW", overall_score=0.0, reranker_score=0.0,
                coverage_score=0.0, consistency_score=0.0,
                explanation="No relevant documents found.",
                source_count=0, sources=[],
            )

        avg_rr = sum(r[4] for r in results) / len(results)
        coverage = self._coverage(query, results)
        consistency = self._consistency(results)

        overall = self.rw * avg_rr + self.cw * coverage + self.sw * consistency

        if overall >= CONFIDENCE_HIGH:
            level = "HIGH"
        elif overall >= CONFIDENCE_MEDIUM:
            level = "MEDIUM"
        else:
            level = "LOW"

        sources = list(dict.fromkeys(r[1] for r in results))
        explanation = self._explain(level, avg_rr, coverage, consistency, sources)

        return ConfidenceResult(
            level=level,
            overall_score=round(overall, 4),
            reranker_score=round(avg_rr, 4),
            coverage_score=round(coverage, 4),
            consistency_score=round(consistency, 4),
            explanation=explanation,
            source_count=len(sources),
            sources=sources,
        )

    # -- Sub-scores -----

    def _coverage(self, query, results):
        kw = self._keywords(query)
        if not kw:
            return 0.5
        ctx = " ".join(r[0].lower() for r in results)
        return sum(1 for t in kw if t in ctx) / len(kw)

    def _consistency(self, results):
        if len(results) <= 1:
            return 0.5
        scores = [r[4] for r in results]
        mean = sum(scores) / len(scores)
        std = (sum((s - mean) ** 2 for s in scores) / len(scores)) ** 0.5
        var_score = max(0.0, 1.0 - std * 2)
        src_bonus = min(len(set(r[1] for r in results)) / 3.0, 1.0) * 0.3
        return min(1.0, var_score * 0.7 + src_bonus)

    @staticmethod
    def _keywords(text):
        text = re.sub(r'[^\w\s]', ' ', text.lower())
        stops = {
            'what', 'how', 'why', 'when', 'where', 'which', 'who',
            'is', 'are', 'was', 'were', 'the', 'a', 'an', 'in', 'on',
            'at', 'to', 'for', 'of', 'with', 'and', 'or', 'but',
            'apa', 'bagaimana', 'mengapa', 'kapan', 'dimana', 'yang',
            'dan', 'atau', 'di', 'ke', 'dari', 'untuk', 'dengan',
            'adalah', 'ini', 'itu',
        }
        return [t for t in text.split() if t not in stops and len(t) > 2]

    @staticmethod
    def _explain(level, rr, cov, cons, sources):
        parts = []
        if level == "HIGH":
            parts.append("Strong evidence found.")
        elif level == "MEDIUM":
            parts.append("Partial evidence found.")
        else:
            parts.append("Weak evidence — answer may be unreliable.")
        if rr < 0.3:
            parts.append("Low passage relevance.")
        if cov < 0.5:
            parts.append("Some query terms not found in documents.")
        if len(sources) >= 3:
            parts.append(f"Corroborated across {len(sources)} sources.")
        return " ".join(parts)