"""
EdgeStudy v2 — Agentic Mode Entry Point
========================================
JANGAN hapus main.py lama. File ini TERPISAH.

v1 (main.py)    = single-pass RAG (baseline untuk paper)
v2 (main_v2.py) = agentic adaptive RAG (sistem baru)

Usage:
    python main_v2.py --test
    python main_v2.py --query "effect of biofloc on Vibrio resistance"
    python main_v2.py --compare "optimal DO for shrimp ponds"
"""

import argparse
import json
import time
import sys
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("edgestudy_v2")


# ============================================================
# DEPENDENCY CHECK
# ============================================================

def check_dependencies():
    """Cek semua dependency sebelum jalan."""
    missing = []
    try:
        import langgraph
    except ImportError:
        missing.append("langgraph")

    try:
        import faiss
    except ImportError:
        missing.append("faiss-cpu")

    try:
        from rank_bm25 import BM25Okapi
    except ImportError:
        missing.append("rank-bm25")

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        missing.append("sentence-transformers")

    if missing:
        print("\n[ERROR] Missing dependencies:")
        for m in missing:
            print(f"  pip install {m}")
        sys.exit(1)


# ============================================================
# COMMAND: AGENTIC QUERY
# ============================================================

def run_agentic_query(query, max_iterations=4, domain="shrimp aquaculture"):
    from agents.agentic_graph import EdgeStudyAgenticAssistant

    print(f"\n{'='*60}")
    print(f"  EdgeStudy v2 — Agentic Query")
    print(f"{'='*60}")
    print(f"  Query     : {query}")
    print(f"  Max iter  : {max_iterations}")
    print(f"  Domain    : {domain}")
    print(f"{'='*60}\n")

    assistant = EdgeStudyAgenticAssistant()
    result = assistant.query(
        question=query,
        domain=domain,
        max_iterations=max_iterations,
    )

    print(f"\n{'='*60}")
    print(f"  RESULT")
    print(f"{'='*60}")
    print(f"  Iterations  : {result['iterations_used']}")
    print(f"  Stop reason : {result['stop_reason']}")
    print(f"  Latency     : {result['total_latency_s']:.2f}s")
    print(f"  Confidence  : {result['confidence_trajectory']}")

    print(f"\n  Sub-queries:")
    for i, sq in enumerate(result['sub_queries'], 1):
        print(f"    {i}. {sq}")

    print(f"\n  Citations ({len(result['citations'])}):")
    for c in result['citations'][:10]:
        print(f"    - {c}")

    print(f"\n{'─'*60}")
    print(f"  ANSWER:")
    print(f"{'─'*60}")
    print(f"  {result['answer']}")
    print(f"{'='*60}\n")

    return result


# ============================================================
# COMMAND: COMPARE V1 vs V2
# ============================================================

def run_comparison(query, domain="shrimp aquaculture"):
    from core import EdgeStudyAssistant
    from agents.agentic_graph import EdgeStudyAgenticAssistant

    print(f"\n{'='*60}")
    print(f"  EdgeStudy v1 vs v2 Comparison")
    print(f"{'='*60}")
    print(f"  Query: {query}")
    print(f"{'='*60}\n")

    # --- V1 ---
    print("[V1] Running single-pass RAG...")
    v1 = EdgeStudyAssistant()
    t1_start = time.time()
    v1_answer = v1.ask(query, show_confidence=True)
    t1_elapsed = time.time() - t1_start

    # --- V1 ---
    print("[V1] Running single-pass RAG...")
    v1 = EdgeStudyAssistant()
    t1_start = time.time()
    v1_answer = v1.ask(query, show_confidence=True)
    t1_elapsed = time.time() - t1_start

    # --- Bebaskan memori V1 sebelum load V2 ---
    del v1
    import gc
    gc.collect()

    # --- V2 ---
    print("[V2] Running agentic RAG...")
    v2 = EdgeStudyAgenticAssistant()
    t2_start = time.time()
    v2_result = v2.query(question=query, domain=domain, max_iterations=3)
    t2_elapsed = time.time() - t2_start

    # --- Comparison ---
    print(f"\n{'='*60}")
    print(f"  COMPARISON RESULTS")
    print(f"{'='*60}")

    rows = [
        ("Metric", "V1 (Single-pass)", "V2 (Agentic)"),
        ("Latency", f"{t1_elapsed:.2f}s", f"{t2_elapsed:.2f}s"),
        ("Iterations", "1", f"{v2_result['iterations_used']}"),
        ("Citations", "N/A", f"{len(v2_result['citations'])}"),
        ("Confidence", "N/A", f"{v2_result['confidence_trajectory']}"),
    ]
    for row in rows:
        print(f"  {row[0]:<20} {row[1]:<25} {row[2]}")

    print(f"\n{'─'*60}")
    print(f"  V1 ANSWER:\n  {str(v1_answer)[:500]}")
    print(f"\n{'─'*60}")
    print(f"  V2 ANSWER:\n  {v2_result['answer'][:500]}")
    print(f"\n{'='*60}")

    # Save
    from pathlib import Path
    Path("results").mkdir(exist_ok=True)
    outpath = f"results/comparison_{int(time.time())}.json"
    try:
        output = {
            "query": query,
            "v1": {"answer": str(v1_answer)[:1000], "latency_s": t1_elapsed},
            "v2": {
                "answer": v2_result["answer"][:1000],
                "latency_s": t2_elapsed,
                "iterations": v2_result["iterations_used"],
                "confidence": v2_result["confidence_trajectory"],
                "citations": v2_result["citations"],
            },
        }
        with open(outpath, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        print(f"  Saved to: {outpath}")
    except Exception as e:
        print(f"  Could not save: {e}")


# ============================================================
# COMMAND: SMOKE TEST
# ============================================================

def run_smoke_test():
    """Test semua komponen satu per satu."""
    results = []

    def test(name, fn):
        try:
            start = time.time()
            fn()
            elapsed = time.time() - start
            print(f"  [PASS] {name} ({elapsed:.2f}s)")
            results.append((name, "PASS", elapsed))
        except Exception as e:
            print(f"  [FAIL] {name} -> {e}")
            results.append((name, "FAIL", str(e)))

    print(f"\n{'='*60}")
    print(f"  EdgeStudy v2 — Smoke Test")
    print(f"{'='*60}\n")

    # ---- Test 1: Import v1 core ----
    test("Import v1 (core.py)", lambda: __import__("core"))

    # ---- Test 2: Import agentic graph ----
    def test_agentic():
        from agents.agentic_graph import EdgeStudyAgenticAssistant
        assert EdgeStudyAgenticAssistant is not None
    test("Import agentic_graph (EdgeStudyAgenticAssistant)", test_agentic)

    # ---- Test 3: Import jetson optimizer ----
    def test_jetson():
        from agents.jetson_optimizer import PowerProfiler, MemoryManager
        assert PowerProfiler is not None
    test("Import jetson_optimizer (PowerProfiler)", test_jetson)

    # ---- Test 4: Import benchmark runner ----
    def test_benchmark():
        from evaluation.benchmark_runner import BenchmarkRunner
        assert BenchmarkRunner is not None
    test("Import benchmark_runner", test_benchmark)

    # ---- Test 5: RAG pipeline ----
    def test_pipeline():
        from pipeline.rag_pipeline import RAGPipeline
        p = RAGPipeline()
        p._ensure_index_loaded()
        assert p._index is not None, "No index. Run: python main.py --build-index"
    test("RAG Pipeline (index loaded)", test_pipeline)

    # ---- Test 6: LLM engine ----
    def test_llm():
        from engines.llm_engine import LLMEngine
        llm = LLMEngine()
        llm.load()
        out = llm.generate("Hello", max_tokens=10)
        assert len(out) > 0, "LLM returned empty"
    test("LLM Engine (LLMEngine)", test_llm)

    # ---- Test 7: Query decomposer ----
    def test_decomposer():
        from agents.agentic_graph import QueryDecomposer
        from engines.llm_engine import LLMEngine
        d = QueryDecomposer(LLMEngine())
        r = d.decompose("biofloc technology for shrimp")
        assert len(r["sub_queries"]) >= 1, "No sub-queries"
    test("Query Decomposer", test_decomposer)

    # ---- Test 8: Confidence scorer ----
    def test_confidence():
        from pipeline.confidence import ConfidenceScorer
        scorer = ConfidenceScorer()
        result = scorer.compute("test query", [])
        assert result.level == "LOW"
    test("Confidence Scorer", test_confidence)

    # ---- Test 9: Memory manager ----
    def test_memory():
        from agents.jetson_optimizer import MemoryManager
        mm = MemoryManager()
        usage = mm.get_current_usage()
        assert "total_gb" in usage or "error" in usage
    test("Memory Manager", test_memory)

    # ---- Summary ----
    passed = sum(1 for _, s, _ in results if s == "PASS")
    total = len(results)
    print(f"\n{'='*60}")
    print(f"  Result: {passed}/{total} passed")
    print(f"{'='*60}\n")

    if passed < total:
        print("  Failed tests — fix before running benchmarks:")
        for name, status, detail in results:
            if status == "FAIL":
                print(f"    - {name}: {detail}")
    else:
        print("  All tests passed! Ready to run:")
        print("    python main_v2.py --query 'biofloc C:N ratio'")

    return passed == total


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="EdgeStudy v2 — Agentic Adaptive RAG",
    )

    parser.add_argument("--query", "-q", type=str, help="Run agentic query")
    parser.add_argument("--max-iter", type=int, default=4)
    parser.add_argument("--domain", type=str, default="shrimp aquaculture")
    parser.add_argument("--compare", type=str, metavar="QUERY",
        help="Compare v1 vs v2 on same query")
    parser.add_argument("--test", action="store_true",
        help="Smoke test all components")

    args = parser.parse_args()

    check_dependencies()

    if args.test:
        run_smoke_test()
    elif args.query:
        run_agentic_query(args.query, args.max_iter, args.domain)
    elif args.compare:
        run_comparison(args.compare, args.domain)
    else:
        parser.print_help()
        print("\n  Quick start:")
        print("    python main_v2.py --test")
        print("    python main_v2.py --query 'biofloc C:N ratio'")
        print("    python main_v2.py --compare 'optimal DO for shrimp'")


if __name__ == "__main__":
    main()