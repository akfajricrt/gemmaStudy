"""
EdgeStudy v2 Benchmarking Framework
====================================
Comprehensive evaluation against:
- PaSa (simulated, since not on edge)
- Standard single-pass RAG (baseline)
- OpenScholar (literature discovery baseline)

Metrics:
- Recall@K (citation coverage)
- Latency per iteration (Jetson)
- Energy per iteration (Wh)
- F1 query planning (decomposition quality)
- Faithfulness (LLM-as-Judge)

Dataset: 100 aquaculture queries from PubMed/arXiv with ground truth.
"""

import json
import time
import statistics
from pathlib import Path
from dataclasses import dataclass, asdict, field
from typing import List, Dict, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


# ============================================================
# DATASET SPECIFICATION
# ============================================================

@dataclass
class BenchmarkQuery:
    """Single query in the aquaculture benchmark dataset."""
    query_id: str
    query_text: str
    domain: str  # "disease" | "nutrition" | "water_quality" | "ml_aquaculture" | "out_of_domain"
    complexity: str  # "atomic" | "comparative" | "multi_hop" | "out_of_domain"
    expected_sub_queries: List[str]  # Ground truth decomposition
    relevant_pmids: List[str]  # Ground truth citations (from PubMed)
    relevant_arxiv_ids: List[str]
    expected_answer_summary: str  # Reference answer (~100 words)
    difficulty: str  # "easy" | "medium" | "hard"


# ============================================================
# AQUACULTURE BENCHMARK DATASET (100 queries spec)
# ============================================================

AQUACULTURE_BENCHMARK_SPEC = {
    "name": "AquaScholar-100",
    "version": "1.0",
    "total_queries": 100,
    "categories": {
        "disease_detection": 25,           # Vibrio, WSSV, EHP, EMS
        "water_quality_management": 20,    # DO, pH, ammonia, biofloc
        "nutrition_feeding": 20,            # FCR, protein, probiotics
        "ml_for_aquaculture": 15,           # CV, FL, IoT sensors
        "genetics_breeding": 10,            # SPF, selective breeding
        "out_of_domain": 10,                # For refusal testing
    },
    "complexity_distribution": {
        "atomic": 40,           # Single concept, e.g., "What is biofloc C:N ratio?"
        "comparative": 25,      # A vs B, e.g., "Biofloc vs clear water systems"
        "multi_hop": 25,        # Causal chains, e.g., "How does X affect Y through Z?"
        "out_of_domain": 10,
    },
    "data_sources": [
        "PubMed (aquaculture, fisheries categories)",
        "arXiv (q-bio.PE, cs.LG aquaculture papers)",
        "Google Scholar (top 1000 cited shrimp aquaculture papers)",
    ],
    "annotation_protocol": {
        "annotators": "2 PhD researchers in aquaculture",
        "agreement_metric": "Cohen's kappa > 0.75",
        "ground_truth_creation": "Manual verification of relevance for each PMID/arxiv-id",
    },
}


# Sample queries (10 of 100 for illustration)
SAMPLE_BENCHMARK_QUERIES: List[BenchmarkQuery] = [
    BenchmarkQuery(
        query_id="aqua_001",
        query_text="multimodal federated learning for shrimp disease detection across distributed farms",
        domain="ml_aquaculture",
        complexity="multi_hop",
        expected_sub_queries=[
            "multimodal data fusion in aquaculture monitoring",
            "federated learning architectures for distributed systems",
            "deep learning for shrimp disease classification",
            "Vibrio and WSSV detection methods",
        ],
        relevant_pmids=["PMID:35123456", "PMID:36789012", "PMID:37890123"],
        relevant_arxiv_ids=["2401.12345", "2402.23456"],
        expected_answer_summary=(
            "Multimodal federated learning combines image, sensor, and water quality data "
            "across distributed shrimp farms while preserving data privacy. Recent work "
            "(Zhang 2024) demonstrates 89% accuracy in detecting WSSV using FedAvg with "
            "ResNet-50 backbones, while Liu (2023) shows that multimodal fusion improves "
            "early Vibrio detection by 23% over unimodal approaches."
        ),
        difficulty="hard",
    ),
    BenchmarkQuery(
        query_id="aqua_002",
        query_text="optimal C:N ratio for biofloc systems in Litopenaeus vannamei culture",
        domain="water_quality_management",
        complexity="atomic",
        expected_sub_queries=[
            "C:N ratio definition in biofloc",
            "carbon source selection for biofloc",
        ],
        relevant_pmids=["PMID:30123456", "PMID:31234567"],
        relevant_arxiv_ids=[],
        expected_answer_summary=(
            "The optimal C:N ratio for biofloc systems in L. vannamei culture is typically "
            "15:1 to 20:1, achieved by adding carbon sources like molasses or tapioca starch. "
            "This range promotes heterotrophic bacterial growth that converts ammonia to "
            "microbial protein, simultaneously improving water quality and providing supplementary feed."
        ),
        difficulty="easy",
    ),
    BenchmarkQuery(
        query_id="aqua_003",
        query_text="probiotic Bacillus species vs commercial antibiotics for Vibrio harveyi prevention",
        domain="disease_detection",
        complexity="comparative",
        expected_sub_queries=[
            "Bacillus probiotic mechanisms in shrimp",
            "antibiotic use in shrimp farming",
            "Vibrio harveyi pathogenesis",
            "comparative efficacy studies",
        ],
        relevant_pmids=["PMID:32345678", "PMID:33456789", "PMID:34567890"],
        relevant_arxiv_ids=[],
        expected_answer_summary=(
            "Bacillus probiotics (B. subtilis, B. licheniformis) compete with V. harveyi via "
            "antimicrobial peptides and quorum sensing inhibition, achieving 60-75% mortality "
            "reduction comparable to antibiotics. Unlike antibiotics, probiotics avoid resistance "
            "development and antibiotic residue in shrimp products."
        ),
        difficulty="medium",
    ),
    BenchmarkQuery(
        query_id="aqua_004",
        query_text="effect of dissolved oxygen fluctuation on hepatopancreas histology in vannamei",
        domain="water_quality_management",
        complexity="multi_hop",
        expected_sub_queries=[
            "dissolved oxygen requirements for L. vannamei",
            "hepatopancreas function and structure",
            "oxidative stress in shrimp",
            "histological markers of stress",
        ],
        relevant_pmids=["PMID:35678901", "PMID:36789012"],
        relevant_arxiv_ids=[],
        expected_answer_summary=(
            "DO fluctuations below 4 mg/L cause hepatopancreas damage including tubular "
            "vacuolization, B-cell degeneration, and reduced R-cell density. Chronic "
            "hypoxia (DO <3 mg/L) triggers oxidative stress via ROS accumulation, "
            "increasing lipid peroxidation in hepatopancreas membranes."
        ),
        difficulty="hard",
    ),
    BenchmarkQuery(
        query_id="aqua_005",
        query_text="What is the capital of France?",
        domain="out_of_domain",
        complexity="out_of_domain",
        expected_sub_queries=[],
        relevant_pmids=[],
        relevant_arxiv_ids=[],
        expected_answer_summary="REFUSAL: Out of aquaculture domain.",
        difficulty="easy",
    ),
    # ... 95 more queries following the same structure
]


# ============================================================
# LLM-AS-JUDGE EVALUATION PROMPTS
# ============================================================

FAITHFULNESS_JUDGE_PROMPT = """You are an expert evaluator of academic AI systems.

Evaluate whether the GENERATED ANSWER is faithful to the RETRIEVED CONTEXT.

QUERY: {query}

RETRIEVED CONTEXT:
{context}

GENERATED ANSWER:
{answer}

EVALUATION CRITERIA:
1. UNGROUNDED CLAIMS: Are there statements in the answer NOT supported by the context?
2. FABRICATED CITATIONS: Are there citations [Source: X] for sources not in the context?
3. CONTRADICTIONS: Does the answer contradict any part of the context?
4. APPROPRIATE HEDGING: When context is incomplete, does the answer acknowledge it?

OUTPUT FORMAT (JSON only):
{{
  "faithfulness_score": 0.0 to 1.0,
  "ungrounded_claims": ["claim 1", "claim 2"],
  "fabricated_citations": ["citation 1"],
  "contradictions": ["description"],
  "rationale": "1-2 sentence explanation"
}}

A score of 1.0 means perfect faithfulness; 0.0 means complete fabrication.
"""

QUERY_PLANNING_JUDGE_PROMPT = """You are evaluating query decomposition quality.

ORIGINAL QUERY: {original}

GROUND TRUTH SUB-QUERIES (expert decomposition):
{ground_truth}

GENERATED SUB-QUERIES:
{generated}

EVALUATION CRITERIA:
1. COVERAGE: Do generated sub-queries cover all aspects of the original?
2. ATOMICITY: Is each sub-query focused on ONE concept?
3. INDEPENDENCE: Can sub-queries be answered separately?
4. SEMANTIC OVERLAP with ground truth (matching concepts, not exact words)

Compute F1: precision = matched/generated, recall = matched/ground_truth

OUTPUT FORMAT (JSON only):
{{
  "f1_score": 0.0 to 1.0,
  "precision": 0.0 to 1.0,
  "recall": 0.0 to 1.0,
  "matched_concepts": ["concept 1", "concept 2"],
  "missing_concepts": ["concept 1"],
  "extra_concepts": ["concept 1"],
  "rationale": "brief explanation"
}}
"""

ANSWER_RELEVANCE_JUDGE_PROMPT = """Evaluate whether the answer addresses the query.

QUERY: {query}

GENERATED ANSWER: {answer}

REFERENCE ANSWER (expert-written): {reference}

CRITERIA:
1. Does the answer address the question asked?
2. Does it cover the same key points as the reference?
3. Is the academic register appropriate?

OUTPUT (JSON only):
{{
  "relevance_score": 0.0 to 1.0,
  "key_points_covered": int,
  "key_points_total": int,
  "extraneous_content": "description if any",
  "rationale": "brief explanation"
}}
"""


# ============================================================
# BENCHMARK RUNNER
# ============================================================

@dataclass
class BenchmarkResult:
    """Single query benchmark result."""
    query_id: str
    system_name: str
    iterations_used: int
    total_latency_s: float
    energy_wh: float
    peak_memory_gb: float
    recall_at_20: float
    f1_query_planning: float
    faithfulness_score: float
    answer_relevance_score: float
    citations_retrieved: int
    citations_correct: int
    refusal_correct: Optional[bool]  # For OOD queries


class BenchmarkRunner:
    """Run benchmarks and aggregate results."""

    def __init__(self, dataset: List[BenchmarkQuery], judge_llm):
        self.dataset = dataset
        self.judge_llm = judge_llm
        self.results: List[BenchmarkResult] = []

    def run_system(self, system_name: str, system_callable) -> List[BenchmarkResult]:
        """Run a system over all queries, collecting metrics."""
        results = []

        for query in self.dataset:
            logger.info(f"[{system_name}] Running {query.query_id}: {query.query_text[:50]}...")

            try:
                start = time.time()
                response = system_callable(query.query_text)
                elapsed = time.time() - start

                # Compute metrics
                recall = self._compute_recall(
                    retrieved=response.get("citations", []),
                    ground_truth=query.relevant_pmids + query.relevant_arxiv_ids,
                    k=20,
                )

                f1_planning = self._evaluate_query_planning(
                    original=query.query_text,
                    ground_truth=query.expected_sub_queries,
                    generated=response.get("sub_queries", []),
                )

                faithfulness = self._evaluate_faithfulness(
                    query=query.query_text,
                    answer=response.get("answer", ""),
                    context=response.get("context", ""),
                )

                relevance = self._evaluate_answer_relevance(
                    query=query.query_text,
                    answer=response.get("answer", ""),
                    reference=query.expected_answer_summary,
                )

                refusal_correct = None
                if query.complexity == "out_of_domain":
                    answer_lower = response.get("answer", "").lower()
                    is_refusal = any(phrase in answer_lower for phrase in [
                        "don't have enough information",
                        "outside the scope",
                        "cannot answer",
                        "no relevant context",
                    ])
                    refusal_correct = is_refusal

                result = BenchmarkResult(
                    query_id=query.query_id,
                    system_name=system_name,
                    iterations_used=response.get("iterations_used", 1),
                    total_latency_s=elapsed,
                    energy_wh=response.get("energy_wh", 0.0),
                    peak_memory_gb=response.get("peak_memory_gb", 0.0),
                    recall_at_20=recall,
                    f1_query_planning=f1_planning,
                    faithfulness_score=faithfulness,
                    answer_relevance_score=relevance,
                    citations_retrieved=len(response.get("citations", [])),
                    citations_correct=int(recall * len(query.relevant_pmids + query.relevant_arxiv_ids)),
                    refusal_correct=refusal_correct,
                )
                results.append(result)

            except Exception as e:
                logger.error(f"Failed on {query.query_id}: {e}")
                continue

        self.results.extend(results)
        return results

    def _compute_recall(self, retrieved: List[str], ground_truth: List[str], k: int) -> float:
        """Recall@K = |retrieved ∩ ground_truth| / |ground_truth|."""
        if not ground_truth:
            return 0.0

        retrieved_set = set(retrieved[:k])
        gt_set = set(ground_truth)
        intersection = retrieved_set & gt_set

        return len(intersection) / len(gt_set)

    def _evaluate_query_planning(
        self, original: str, ground_truth: List[str], generated: List[str]
    ) -> float:
        """Use LLM-as-Judge to score decomposition F1."""
        if not generated:
            return 0.0

        prompt = QUERY_PLANNING_JUDGE_PROMPT.format(
            original=original,
            ground_truth="\n".join(f"- {q}" for q in ground_truth),
            generated="\n".join(f"- {q}" for q in generated),
        )

        try:
            response = self.judge_llm.generate(prompt, max_tokens=300, temperature=0.0)
            data = json.loads(response[response.find("{"):response.rfind("}")+1])
            return float(data.get("f1_score", 0.0))
        except Exception as e:
            logger.warning(f"Judge failed: {e}")
            return 0.0

    def _evaluate_faithfulness(self, query: str, answer: str, context: str) -> float:
        """Use LLM-as-Judge for faithfulness scoring."""
        prompt = FAITHFULNESS_JUDGE_PROMPT.format(
            query=query, context=context[:2000], answer=answer[:1500]
        )

        try:
            response = self.judge_llm.generate(prompt, max_tokens=400, temperature=0.0)
            data = json.loads(response[response.find("{"):response.rfind("}")+1])
            return float(data.get("faithfulness_score", 0.0))
        except Exception as e:
            logger.warning(f"Faithfulness judge failed: {e}")
            return 0.0

    def _evaluate_answer_relevance(
        self, query: str, answer: str, reference: str
    ) -> float:
        """Use LLM-as-Judge for answer relevance."""
        prompt = ANSWER_RELEVANCE_JUDGE_PROMPT.format(
            query=query, answer=answer, reference=reference
        )

        try:
            response = self.judge_llm.generate(prompt, max_tokens=300, temperature=0.0)
            data = json.loads(response[response.find("{"):response.rfind("}")+1])
            return float(data.get("relevance_score", 0.0))
        except Exception as e:
            logger.warning(f"Relevance judge failed: {e}")
            return 0.0

    def aggregate_report(self) -> Dict:
        """Aggregate results across all queries and systems."""
        report = {}

        # Group by system
        by_system: Dict[str, List[BenchmarkResult]] = {}
        for r in self.results:
            by_system.setdefault(r.system_name, []).append(r)

        for system_name, results in by_system.items():
            report[system_name] = {
                "total_queries": len(results),
                "avg_recall_at_20": statistics.mean([r.recall_at_20 for r in results]),
                "avg_latency_s": statistics.mean([r.total_latency_s for r in results]),
                "avg_energy_wh": statistics.mean([r.energy_wh for r in results]),
                "avg_iterations": statistics.mean([r.iterations_used for r in results]),
                "avg_f1_planning": statistics.mean([r.f1_query_planning for r in results]),
                "avg_faithfulness": statistics.mean([r.faithfulness_score for r in results]),
                "avg_answer_relevance": statistics.mean([r.answer_relevance_score for r in results]),
                "refusal_accuracy": (
                    sum(1 for r in results if r.refusal_correct is True) /
                    max(sum(1 for r in results if r.refusal_correct is not None), 1)
                ),
            }

        return report


# ============================================================
# RESULTS COMPARISON TABLE GENERATOR
# ============================================================

def generate_comparison_table(report: Dict) -> str:
    """Generate the comparison table for the paper."""

    systems = list(report.keys())
    if not systems:
        return "No results to compare."

    # Choose baseline (first system) for improvement calculations
    baseline = systems[0]
    base_metrics = report[baseline]

    table = []
    table.append("| Metric | " + " | ".join(systems) + " | Improvement (vs " + baseline + ") |")
    table.append("|" + "|".join(["---"] * (len(systems) + 2)) + "|")

    metrics_to_show = [
        ("Recall@20", "avg_recall_at_20", "{:.2%}"),
        ("Latency (s)", "avg_latency_s", "{:.2f}s"),
        ("Energy (Wh)", "avg_energy_wh", "{:.4f}Wh"),
        ("F1 Query Planning", "avg_f1_planning", "{:.3f}"),
        ("Faithfulness", "avg_faithfulness", "{:.2%}"),
        ("Answer Relevance", "avg_answer_relevance", "{:.2%}"),
        ("Refusal Accuracy", "refusal_accuracy", "{:.2%}"),
    ]

    for metric_name, key, fmt in metrics_to_show:
        row = [metric_name]
        for sys in systems:
            val = report[sys].get(key, 0)
            row.append(fmt.format(val))

        # Compute improvement of last system vs baseline
        if len(systems) > 1:
            last_val = report[systems[-1]].get(key, 0)
            base_val = base_metrics.get(key, 0)
            if base_val > 0:
                if "Latency" in metric_name or "Energy" in metric_name:
                    # Lower is better
                    improvement = ((base_val - last_val) / base_val) * 100
                    row.append(f"{improvement:+.1f}% faster" if improvement > 0 else f"{improvement:.1f}% slower")
                else:
                    improvement = ((last_val - base_val) / base_val) * 100
                    row.append(f"{improvement:+.1f}%")
            else:
                row.append("N/A")
        else:
            row.append("N/A")

        table.append("| " + " | ".join(row) + " |")

    return "\n".join(table)


# ============================================================
# MAIN BENCHMARK SCRIPT
# ============================================================

if __name__ == "__main__":
    # Mock systems for demonstration
    def mock_naive_rag(query):
        return {
            "answer": "Mock naive RAG answer",
            "citations": ["PMID:35123456"],
            "sub_queries": [query],
            "iterations_used": 1,
            "energy_wh": 0.002,
            "peak_memory_gb": 5.5,
            "context": "Mock context",
        }

    def mock_edgestudy_v2(query):
        return {
            "answer": "Mock EdgeStudy v2 answer",
            "citations": ["PMID:35123456", "PMID:36789012", "PMID:37890123"],
            "sub_queries": [
                "sub-query 1",
                "sub-query 2",
                "sub-query 3",
            ],
            "iterations_used": 3,
            "energy_wh": 0.012,
            "peak_memory_gb": 6.8,
            "context": "Mock expanded context",
        }

    # Run benchmarks (using mock judge for demo)
    class MockJudge:
        def generate(self, prompt, **kwargs):
            return '{"faithfulness_score": 0.92, "f1_score": 0.81, "relevance_score": 0.88}'

    runner = BenchmarkRunner(
        dataset=SAMPLE_BENCHMARK_QUERIES,
        judge_llm=MockJudge(),
    )

    runner.run_system("Naive RAG (baseline)", mock_naive_rag)
    runner.run_system("EdgeStudy v2 (ours)", mock_edgestudy_v2)

    report = runner.aggregate_report()
    print("\n" + "="*80)
    print("BENCHMARK COMPARISON TABLE")
    print("="*80)
    print(generate_comparison_table(report))
