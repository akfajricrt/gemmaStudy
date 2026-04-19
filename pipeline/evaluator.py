"""
RAG Evaluation Framework.

Metrik:
  1. Retrieval Relevance — Apakah chunks yang diambil relevan?
  2. Faithfulness       — Apakah jawaban LLM faithful terhadap context?
  3. Answer Relevance   — Apakah jawaban menjawab pertanyaan?
  4. Context Precision   — Apakah chunk terbaik di posisi atas?
  5. Confidence Calibration — Apakah confidence score akurat?

Dua mode:
  A. LLM-as-Judge (menggunakan LLM untuk scoring)
  B. Heuristic (rule-based, tanpa LLM tambahan)
"""

import json
import re
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, asdict

from config import EVAL_OUTPUT_DIR, EVAL_LLM_JUDGE

logger = logging.getLogger("EdgeStudy.Evaluator")


@dataclass
class TestCase:
    question: str
    expected_answer: Optional[str] = None
    expected_sources: Optional[List[str]] = None
    category: str = "general"


@dataclass
class EvalMetrics:
    question: str
    generated_answer: str
    retrieval_relevance: float
    faithfulness: float
    answer_relevance: float
    context_precision: float
    confidence_level: str
    confidence_score: float
    confidence_calibrated: bool
    num_sources: int
    sources: List[str]
    category: str
    details: Dict[str, Any]


@dataclass
class EvalReport:
    timestamp: str
    total_questions: int
    metrics: List[EvalMetrics]
    summary: Dict[str, float]
    config_snapshot: Dict[str, Any]


class RAGEvaluator:
    """Framework evaluasi untuk RAG pipeline."""

    def __init__(self, assistant):
        self.assistant = assistant
        self.rag = assistant.rag
        self.llm = assistant.llm

    def evaluate_dataset(self, test_cases: List[TestCase], verbose=True) -> EvalReport:
        all_metrics = []
        for i, tc in enumerate(test_cases):
            if verbose:
                logger.info("[%d/%d] %s", i + 1, len(test_cases), tc.question[:80])
            m = self._evaluate_single(tc)
            all_metrics.append(m)
            if verbose:
                logger.info(
                    "  faith=%.2f relev=%.2f answer=%.2f conf=%s(%.2f)",
                    m.faithfulness, m.retrieval_relevance,
                    m.answer_relevance, m.confidence_level, m.confidence_score,
                )

        return EvalReport(
            timestamp=datetime.now().isoformat(),
            total_questions=len(test_cases),
            metrics=all_metrics,
            summary=self._summary(all_metrics),
            config_snapshot=self._config_snapshot(),
        )

    def _evaluate_single(self, tc: TestCase) -> EvalMetrics:
        from pipeline.confidence import ConfidenceScorer
        from config import TOP_K

        raw = self.rag.retrieve(tc.question, top_k=TOP_K)

        # Pastikan results punya 5 elemen (dengan reranker_score)
        if raw and len(raw[0]) >= 5:
            filtered = raw
        else:
            filtered = [(r[0], r[1], r[2], r[3], r[2]) for r in raw]

        answer = self.assistant.ask(tc.question, show_confidence=False)

        scorer = ConfidenceScorer()
        confidence = scorer.compute(tc.question, filtered)

        chunks = [r[0] for r in raw]
        sources = [r[1] for r in raw]

        retrieval_rel = self._retrieval_relevance(tc.question, chunks, tc.expected_sources, sources)
        faith = self._faithfulness(tc.question, answer, chunks)
        ans_rel = self._answer_relevance(tc.question, answer, tc.expected_answer)
        ctx_prec = self._context_precision(raw)

        quality = (faith + ans_rel) / 2
        calibrated = self._check_calibration(confidence.level, quality)

        return EvalMetrics(
            question=tc.question,
            generated_answer=answer,
            retrieval_relevance=retrieval_rel,
            faithfulness=faith,
            answer_relevance=ans_rel,
            context_precision=ctx_prec,
            confidence_level=confidence.level,
            confidence_score=confidence.overall_score,
            confidence_calibrated=calibrated,
            num_sources=confidence.source_count,
            sources=confidence.sources,
            category=tc.category,
            details={"confidence": confidence.to_dict(), "expected": tc.expected_answer},
        )

    # -- Metrics --------------------------------------------------------

    def _retrieval_relevance(self, question, chunks, expected_src, actual_src):
        if expected_src:
            exp = set(s.lower() for s in expected_src)
            act = set(s.lower() for s in actual_src)
            return len(exp & act) / len(exp) if exp else 0.5
        if not chunks:
            return 0.0
        kw = self._kw(question)
        if not kw:
            return 0.5
        scores = [sum(1 for k in kw if k in c.lower()) / len(kw) for c in chunks]
        return sum(scores) / len(scores)

    def _faithfulness(self, question, answer, chunks):
        if not answer.strip() or not chunks:
            return 0.0
        if EVAL_LLM_JUDGE:
            return self._faith_llm(question, answer, chunks)
        return self._faith_heuristic(answer, chunks)

    def _faith_llm(self, question, answer, chunks):
        context = "\n---\n".join(chunks[:3])
        prompt = (
            "<|system|>\n"
            "You are a strict judge. Determine if the answer is supported by context.\n"
            "Respond ONLY with JSON: {\"score\": 0.0-1.0, \"reason\": \"...\"}\n"
            "</s>\n"
            f"<|user|>\nContext:\n{context}\n\nQuestion: {question}\n\n"
            f"Answer: {answer}\n\nIs the answer faithful? JSON only.\n</s>\n"
            "<|assistant|>\n"
        )
        try:
            resp = self.llm.generate(prompt, max_tokens=100)
            return self._parse_score(resp)
        except Exception:
            return self._faith_heuristic(answer, chunks)

    def _faith_heuristic(self, answer, chunks):
        ctx = " ".join(chunks).lower()
        ans = answer.lower()
        aw = set(self._kw(ans))
        cw = set(self._kw(ctx))
        if not aw:
            return 0.0
        uni = len(aw & cw) / len(aw)
        ab = self._ngrams(ans, 2)
        cb = self._ngrams(ctx, 2)
        bi = len(ab & cb) / len(ab) if ab else 0.0
        at = self._ngrams(ans, 3)
        ct = self._ngrams(ctx, 3)
        tri = len(at & ct) / len(at) if at else 0.0

        score = 0.3 * uni + 0.4 * bi + 0.3 * tri

        refusal = ["i don't have enough information", "no relevant documents",
                    "cannot answer", "saya tidak memiliki informasi"]
        if any(p in ans for p in refusal):
            score = 1.0
        return min(1.0, score)

    def _answer_relevance(self, question, answer, expected):
        if not answer.strip():
            return 0.0
        if expected:
            ek = set(self._kw(expected))
            ak = set(self._kw(answer))
            if not ek:
                return 0.5
            r = len(ek & ak) / len(ek)
            p = len(ek & ak) / len(ak) if ak else 0.0
            return 2 * r * p / (r + p) if (r + p) > 0 else 0.0
        qk = self._kw(question)
        if not qk:
            return 0.5
        cov = sum(1 for k in qk if k in answer.lower()) / len(qk)
        if len(answer.split()) < 5:
            cov *= 0.5
        return min(1.0, cov)

    def _context_precision(self, results):
        if not results or len(results) < 2:
            return 1.0 if results else 0.0
        scores = [r[4] if len(r) >= 5 else r[2] for r in results]
        ok = sum(1 for i in range(len(scores) - 1) if scores[i] >= scores[i + 1])
        return ok / (len(scores) - 1)

    @staticmethod
    def _check_calibration(level, quality):
        if level == "HIGH" and quality >= 0.6: return True
        if level == "MEDIUM" and 0.3 <= quality <= 0.8: return True
        if level == "LOW" and quality <= 0.5: return True
        return False

    # -- Summary --------------------------------------------------------

    @staticmethod
    def _summary(metrics):
        if not metrics:
            return {}
        n = len(metrics)
        avg = lambda vals: sum(vals) / len(vals) if vals else 0.0
        return {k: round(v, 4) for k, v in {
            "avg_faithfulness": avg([m.faithfulness for m in metrics]),
            "avg_retrieval_relevance": avg([m.retrieval_relevance for m in metrics]),
            "avg_answer_relevance": avg([m.answer_relevance for m in metrics]),
            "avg_context_precision": avg([m.context_precision for m in metrics]),
            "confidence_calibration_rate": sum(m.confidence_calibrated for m in metrics) / n,
            "high_confidence_pct": sum(1 for m in metrics if m.confidence_level == "HIGH") / n,
            "low_confidence_pct": sum(1 for m in metrics if m.confidence_level == "LOW") / n,
            "total_evaluated": n,
        }.items()}

    def save_report(self, report: EvalReport, name="eval") -> Path:
        EVAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fp = EVAL_OUTPUT_DIR / f"{name}_{ts}.json"
        with open(fp, "w", encoding="utf-8") as f:
            json.dump({
                "timestamp": report.timestamp,
                "total_questions": report.total_questions,
                "summary": report.summary,
                "config_snapshot": report.config_snapshot,
                "metrics": [asdict(m) for m in report.metrics],
            }, f, indent=2, ensure_ascii=False)
        logger.info("Report saved to %s", fp)
        self._print_summary(report)
        return fp

    @staticmethod
    def _print_summary(r):
        s = r.summary
        print("\n" + "=" * 60)
        print("  RAG EVALUATION REPORT")
        print("=" * 60)
        print(f"  Date           : {r.timestamp}")
        print(f"  Questions      : {r.total_questions}")
        print("-" * 60)
        print(f"  Faithfulness   : {s.get('avg_faithfulness', 0):.2%}")
        print(f"  Retrieval Rel. : {s.get('avg_retrieval_relevance', 0):.2%}")
        print(f"  Answer Rel.    : {s.get('avg_answer_relevance', 0):.2%}")
        print(f"  Context Prec.  : {s.get('avg_context_precision', 0):.2%}")
        print("-" * 60)
        print(f"  Confidence Cal.: {s.get('confidence_calibration_rate', 0):.2%}")
        print(f"  High Conf %    : {s.get('high_confidence_pct', 0):.2%}")
        print(f"  Low Conf %     : {s.get('low_confidence_pct', 0):.2%}")
        print("=" * 60 + "\n")

    # -- Helpers --------------------------------------------------------

    @staticmethod
    def _kw(text):
        text = re.sub(r'[^\w\s]', ' ', text.lower())
        stops = {'what','how','why','when','where','which','who','is','are','was',
                 'were','the','a','an','in','on','at','to','for','of','with','and',
                 'or','but','yang','dan','di','ke','dari','untuk','dengan','adalah'}
        return [t for t in text.split() if t not in stops and len(t) > 2]

    @staticmethod
    def _ngrams(text, n):
        w = text.split()
        return set(" ".join(w[i:i+n]) for i in range(len(w) - n + 1))

    @staticmethod
    def _parse_score(resp):
        try:
            m = re.search(r'\{[^}]+\}', resp)
            if m:
                return max(0.0, min(1.0, float(json.loads(m.group()).get("score", 0.5))))
        except Exception:
            pass
        m = re.search(r'(\d+\.?\d*)', resp)
        if m:
            v = float(m.group(1))
            return max(0.0, min(1.0, v / 100 if v > 1 else v))
        return 0.5

    def _config_snapshot(self):
        from config import (CHUNK_SIZE, CHUNK_OVERLAP, TOP_K, FINAL_TOP_K,
                            MIN_SIM_SCORE, SEMANTIC_WEIGHT, BM25_WEIGHT,
                            RERANKER_ENABLED, RERANKER_MODEL_ID, EMBED_MODEL_ID)
        return {
            "chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP,
            "top_k": TOP_K, "final_top_k": FINAL_TOP_K,
            "min_sim_score": MIN_SIM_SCORE,
            "semantic_weight": SEMANTIC_WEIGHT, "bm25_weight": BM25_WEIGHT,
            "reranker_enabled": RERANKER_ENABLED,
            "reranker_model": RERANKER_MODEL_ID,
            "embed_model": EMBED_MODEL_ID,
        }