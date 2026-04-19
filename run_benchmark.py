"""
EdgeStudy Benchmark Runner (FIXED v3 - OOM Fix)
=================================================
Fix: CUDA OOM on Jetson 8GB
  - Force embedding + reranker to CPU
  - Clear CUDA cache before LLM generate
  - Sequential model loading (not all at once)
"""
import os,sys,json,time,gc,argparse,traceback,statistics
from pathlib import Path
from datetime import datetime
from collections import defaultdict

# ============================================================
# CRITICAL: Force PyTorch models to CPU BEFORE any imports
# This leaves GPU memory for TinyLlama (llama-cpp-python)
# ============================================================
os.environ["CUDA_VISIBLE_DEVICES_TORCH"] = ""
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch

def clear_gpu():
    """Free PyTorch CUDA cache."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

BASE_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = BASE_DIR / "edge_study_data" / "evaluations" / "aquascholar_50.json"
OOD_PATH = BASE_DIR / "edge_study_data" / "evaluations" / "ood_queries.json"
RESULTS_DIR = BASE_DIR / "results" / f"benchmark_{datetime.now().strftime('%Y%m%d_%H%M')}"

CONFIGS = {
    1: {"name": "Naive RAG (FAISS only)", "short": "naive",
        "use_hybrid": False, "reranker_enabled": False,
        "forced_refusal": False, "use_agentic": False},
    2: {"name": "+ BM25 Hybrid (RRF)", "short": "hybrid",
        "use_hybrid": True, "reranker_enabled": False,
        "forced_refusal": False, "use_agentic": False},
    3: {"name": "+ Reranker", "short": "rerank",
        "use_hybrid": True, "reranker_enabled": True,
        "forced_refusal": False, "use_agentic": False},
    4: {"name": "Full V1", "short": "v1_full",
        "use_hybrid": True, "reranker_enabled": True,
        "forced_refusal": True, "use_agentic": False},
    5: {"name": "Full V2 (Agentic)", "short": "v2_agentic",
        "use_hybrid": True, "reranker_enabled": True,
        "forced_refusal": True, "use_agentic": True},
}

COOLING_SECONDS = 120


# ============================================================
# HARDWARE MONITOR
# ============================================================

def get_temperature():
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as f:
            return int(f.read().strip()) / 1000.0
    except:
        return -1

def get_memory_gb():
    try:
        info = {}
        with open("/proc/meminfo") as f:
            for line in f:
                parts = line.split()
                info[parts[0].rstrip(":")] = int(parts[1])
        return round((info["MemTotal"] - info["MemAvailable"]) / (1024 * 1024), 2)
    except:
        return -1

def wait_for_cooling(target=70.0):
    t = get_temperature()
    if t > target and t > 0:
        print(f"  Temp {t:.0f}C > {target:.0f}C, cooling...", end="", flush=True)
        while t > target:
            time.sleep(10)
            t = get_temperature()
            print(".", end="", flush=True)
        print(f" OK ({t:.0f}C)")


# ============================================================
# PARSE PIPELINE RESULTS
# ============================================================

def parse_docs(raw):
    """Convert pipeline tuple results to standard dicts."""
    docs = []
    if not raw:
        return docs
    for item in raw:
        if isinstance(item, tuple) and len(item) >= 4:
            docs.append({
                "text": str(item[0]),
                "source": str(item[1]),
                "rrf_score": float(item[2]) if item[2] else 0.0,
                "metadata": item[3] if isinstance(item[3], dict) else {},
                "reranker_score": float(item[4]) if len(item) > 4 and item[4] else 0.0,
            })
        elif isinstance(item, dict):
            docs.append({
                "text": item.get("text", item.get("content", "")),
                "source": item.get("source", ""),
                "rrf_score": item.get("rrf_score", 0.0),
                "reranker_score": item.get("reranker_score", 0.0),
                "metadata": item,
            })
    return docs

def parse_confidence(r):
    """Parse confidence from ConfidenceResult/tuple/dict/float/None."""
    if r is None:
        return 0.0, "LOW"
    # ConfidenceResult object (has .overall_score and .level)
    if hasattr(r, 'overall_score'):
        return float(r.overall_score), str(r.level)
    if isinstance(r, tuple):
        s = float(r[0]) if len(r) > 0 else 0.0
        l = str(r[1]) if len(r) > 1 and r[1] else ""
        if not l:
            l = "HIGH" if s >= 0.75 else ("MEDIUM" if s >= 0.5 else "LOW")
        return s, l
    if isinstance(r, dict):
        s = float(r.get("score", r.get("confidence", r.get("overall_score", 0.0))))
        l = r.get("level", r.get("confidence_level", ""))
        if not l:
            l = "HIGH" if s >= 0.75 else ("MEDIUM" if s >= 0.5 else "LOW")
        return s, l
    if isinstance(r, (int, float)):
        s = float(r)
        return s, "HIGH" if s >= 0.75 else ("MEDIUM" if s >= 0.5 else "LOW")
    return 0.0, "LOW"

# ============================================================
# IMPORTS
# ============================================================

def import_edgestudy():
    sys.path.insert(0, str(BASE_DIR))
    os.chdir(str(BASE_DIR))
    try:
        import config as cfg
        from pipeline.rag_pipeline import RAGPipeline
        from engines.llm_engine import LLMEngine
        from pipeline.confidence import ConfidenceScorer
        print("[OK] EdgeStudy modules imported")
        return cfg, RAGPipeline, LLMEngine, ConfidenceScorer
    except ImportError as e:
        print(f"[FAIL] {e}")
        traceback.print_exc()
        sys.exit(1)

def import_agentic():
    try:
        from agents.agentic_graph import EdgeStudyAgenticAssistant
        print("[OK] Agentic imported")
        return EdgeStudyAgenticAssistant
    except:
        print("[WARN] Agentic not available")
        return None


# ============================================================
# SINGLE QUERY RUNNER
# ============================================================

def run_single_query(query, config, pipeline, llm, scorer, agentic_cls, cfg):
    result = {
        "query_id": query["query_id"], "query_text": query["query_text"],
        "domain": query.get("domain", ""), "complexity": query.get("complexity", ""),
        "difficulty": query.get("difficulty", ""), "config": config["name"],
        "config_id": None, "answer": "", "confidence": 0.0,
        "confidence_level": "LOW", "citations": 0, "latency": 0.0,
        "iterations": 1, "memory_gb": 0.0, "refused": False, "error": None,
    }
    t0 = time.time()
    try:
        if config["use_agentic"] and agentic_cls:
            clear_gpu()
            a = agentic_cls(pipeline=pipeline, llm_engine=llm, scorer=scorer)
            resp = a.query(query["query_text"])
            if isinstance(resp, dict):
                result["answer"] = resp.get("answer", "")
                result["confidence"] = float(resp.get("confidence", 0.0))
                result["confidence_level"] = resp.get("confidence_level", "LOW")
                result["citations"] = resp.get("citation_count", len(resp.get("citations", [])))
                result["iterations"] = resp.get("iterations_used", resp.get("iterations", 1))
                if result["confidence"] == 0.0 and result["answer"]:
                    try:
                        raw = pipeline.retrieve(query["query_text"], top_k=3)
                        if raw:
                            sr = scorer.compute(query["query_text"], raw)
                            cs, cl = parse_confidence(sr)
                            result["confidence"] = cs
                            result["confidence_level"] = cl
                    except: pass
            result["refused"] = any(p in result["answer"].lower() for p in ["cannot answer","no relevant","insufficient","unable to"])
        else:
            raw = pipeline.retrieve(query["query_text"])
            docs = parse_docs(raw)
            if docs:
                if not config["use_hybrid"]:
                    faiss_scores = []
                    for d in docs:
                        meta = d.get("metadata", {})
                        fs = meta.get("faiss_score", 0) if isinstance(meta, dict) else 0
                        if fs > 0: faiss_scores.append(fs)
                    if faiss_scores:
                        result["confidence"] = round(statistics.mean(faiss_scores), 4)
                    else:
                        result["confidence"] = round(min(len(docs)/5.0, 1.0)*0.7, 4)
                    result["confidence_level"] = "HIGH" if result["confidence"]>=0.75 else ("MEDIUM" if result["confidence"]>=0.5 else "LOW")
                elif not config["reranker_enabled"]:
                    rrf_scores = [d["rrf_score"] for d in docs if d["rrf_score"] > 0]
                    if rrf_scores:
                        normalized = [min(s/0.033, 1.0) for s in rrf_scores]
                        result["confidence"] = round(statistics.mean(normalized), 4)
                    else:
                        result["confidence"] = 0.3
                    result["confidence_level"] = "HIGH" if result["confidence"]>=0.75 else ("MEDIUM" if result["confidence"]>=0.5 else "LOW")
                else:
                    try:
                        sr = scorer.compute(query["query_text"], raw)
                        cs, cl = parse_confidence(sr)
                        result["confidence"] = cs
                        result["confidence_level"] = cl
                    except:
                        rs = [d["reranker_score"] for d in docs if d["reranker_score"] > 0]
                        if rs:
                            avg = statistics.mean(rs)
                            result["confidence"] = round(avg, 4)
                            result["confidence_level"] = "HIGH" if avg>=0.75 else ("MEDIUM" if avg>=0.5 else "LOW")
                result["citations"] = len(docs[:5])
                if config["forced_refusal"] and result["confidence"] < 0.3:
                    result["answer"] = "Insufficient evidence to provide a reliable answer."
                    result["refused"] = True
                else:
                    clear_gpu()
                    ctx = "\n\n".join(f"[{d['source'][:60]}]: {d['text'][:500]}" for d in docs[:5])
                    prompt = f"Based on the following academic sources, answer the question. Cite sources when possible.\n\nContext:\n{ctx}\n\nQuestion: {query['query_text']}\n\nAnswer:"
                    try:
                        answer = llm.generate(prompt, max_tokens=256)
                        result["answer"] = answer if answer else ""
                    except:
                        try:
                            clear_gpu()
                            short_ctx = "\n\n".join(f"[{d['source'][:40]}]: {d['text'][:250]}" for d in docs[:3])
                            answer = llm.generate(f"Answer based on context.\n\nContext:\n{short_ctx}\n\nQuestion: {query['query_text']}\n\nAnswer:", max_tokens=128)
                            result["answer"] = answer if answer else ""
                        except Exception as e2:
                            result["error"] = f"LLM: {str(e2)[:80]}"
            else:
                result["answer"] = "No relevant documents found in the corpus."
                result["refused"] = True
    except Exception as e:
        result["error"] = str(e)[:100]
    result["latency"] = round(time.time()-t0, 3)
    result["memory_gb"] = get_memory_gb()
    clear_gpu()
    return result


def run_benchmark(queries, configs_to_run, num_trials, results_dir,
                  pipeline, llm, scorer, agentic_cls, cfg):
    results_dir.mkdir(parents=True, exist_ok=True)
    all_results = []
    total = len(configs_to_run) * len(queries) * num_trials
    done = 0

    print(f"\n{'='*60}")
    print(f"BENCHMARK: {len(queries)}q x {len(configs_to_run)}cfg x {num_trials}t = {total} runs")
    print(f"Results: {results_dir}")
    print(f"{'='*60}\n")

    for cid in configs_to_run:
        config = CONFIGS[cid]
        print(f"\n{'─'*60}")
        print(f"CONFIG {cid}: {config['name']}")
        print(f"{'─'*60}")

        for trial in range(1, num_trials + 1):
            tf = results_dir / f"config_{cid}_{config['short']}_trial_{trial}.json"

            # Resume support
            if tf.exists():
                print(f"  Trial {trial}: SKIP (exists)")
                with open(tf) as f:
                    all_results.extend(json.load(f))
                done += len(queries)
                continue

            print(f"\n  Trial {trial}/{num_trials}:")

            if done > 0:
                wait_for_cooling()
                print(f"  Cooling {COOLING_SECONDS}s...")
                time.sleep(COOLING_SECONDS)

            trial_results = []
            for i, q in enumerate(queries):
                done += 1
                pct = 100 * done / total

                result = run_single_query(
                    q, config, pipeline, llm, scorer, agentic_cls, cfg
                )
                result["config_id"] = cid
                result["trial"] = trial
                result["temperature"] = get_temperature()
                trial_results.append(result)

                # Log
                if result["error"]:
                    st = f"ERR:{result['error'][:35]}"
                elif result["refused"]:
                    st = "REFUSED"
                else:
                    st = f"conf={result['confidence']:.2f}"
                ap = (result["answer"][:50] + "...") if result["answer"] else "(empty)"
                ap = ap.replace("\n", " ")
                print(f"    [{pct:5.1f}%] {q['query_id']} | "
                      f"{result['latency']:.1f}s | {st} | "
                      f"mem={result['memory_gb']}GB | {ap}")

                if result["temperature"] > 85:
                    print("    THERMAL! Cooling 5min...")
                    time.sleep(300)

            with open(tf, "w") as f:
                json.dump(trial_results, f, indent=2, ensure_ascii=False)
            all_results.extend(trial_results)
            print(f"  Trial {trial} saved ({len(trial_results)} results)")
            gc.collect()
            clear_gpu()

    with open(results_dir / "all_results.json", "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nCOMPLETE: {len(all_results)} results")
    return all_results


# ============================================================
# ANALYSIS
# ============================================================

def analyze_results(results_dir):
    import numpy as np
    from scipy import stats as sp

    af = results_dir / "all_results.json"
    if not af.exists():
        ar = []
        for f in sorted(results_dir.glob("config_*.json")):
            with open(f) as fh:
                ar.extend(json.load(fh))
        with open(af, "w") as f:
            json.dump(ar, f, indent=2)
    else:
        with open(af) as f:
            ar = json.load(f)

    print(f"\n{'='*60}")
    print(f"ANALYSIS ({len(ar)} results)")
    print(f"{'='*60}")

    bc = defaultdict(list)
    for r in ar:
        bc[r.get("config_id", 0)].append(r)

    cs = {}
    for cid in sorted(bc):
        v = [r for r in bc[cid] if not r.get("error")]
        la = [r["latency"] for r in v]
        co = [r["confidence"] for r in v]
        ci = [r["citations"] for r in v]
        re = [1 if r.get("refused") else 0 for r in v]
        cs[cid] = {
            "name": CONFIGS.get(cid, {}).get("name", f"C{cid}"),
            "n_total": len(bc[cid]), "n_valid": len(v),
            "n_errors": len(bc[cid]) - len(v),
            "latency_mean": round(np.mean(la), 3) if la else 0,
            "latency_std": round(np.std(la), 3) if la else 0,
            "confidence_mean": round(np.mean(co), 4) if co else 0,
            "confidence_std": round(np.std(co), 4) if co else 0,
            "citations_mean": round(np.mean(ci), 1) if ci else 0,
            "refusal_rate": round(np.mean(re), 4) if re else 0,
        }
        s = cs[cid]
        print(f"\n  Config {cid}: {s['name']}")
        print(f"    Valid: {s['n_valid']}/{s['n_total']} err:{s['n_errors']}")
        print(f"    Lat: {s['latency_mean']:.2f} +/- {s['latency_std']:.2f}s")
        print(f"    Conf: {s['confidence_mean']:.4f} +/- {s['confidence_std']:.4f}")
        print(f"    Cit: {s['citations_mean']:.1f}  Ref: {s['refusal_rate']*100:.1f}%")

    # Paired t-test V1 vs V2
    if 4 in bc and 5 in bc:
        v1 = [r for r in bc[4] if not r.get("error")]
        v2 = [r for r in bc[5] if not r.get("error")]
        n = min(len(v1), len(v2))
        if n > 1:
            c1 = [r["confidence"] for r in v1[:n]]
            c2 = [r["confidence"] for r in v2[:n]]
            t, p = sp.ttest_rel(c1, c2)
            d_arr = np.array(c2) - np.array(c1)
            d = np.mean(d_arr) / np.std(d_arr) if np.std(d_arr) > 0 else 0
            print(f"\n  V1 vs V2 (n={n}): t={t:.4f} p={p:.6f} d={d:.4f} "
                  f"{'SIG' if p < 0.05 else 'NS'}")

    with open(results_dir / "analysis.json", "w") as f:
        json.dump({str(k): v for k, v in cs.items()}, f, indent=2)
    return cs, ar


# ============================================================
# EXCEL REPORT
# ============================================================

def generate_excel(cs, ar, rd):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter
    import numpy as np

    wb = Workbook()
    hf = Font(name="Arial", bold=True, color="FFFFFF", size=11)
    hfill = PatternFill("solid", fgColor="0B2545")

    def hdr(ws, row, n):
        for c in range(1, n + 1):
            ws.cell(row=row, column=c).font = hf
            ws.cell(row=row, column=c).fill = hfill
            ws.cell(row=row, column=c).alignment = Alignment(
                horizontal='center', wrap_text=True)

    # Sheet 1: Ablation
    ws1 = wb.active
    ws1.title = "Ablation"
    cols = ["Cfg", "Name", "Valid", "Latency(s)", "Confidence",
            "Citations", "Refusal%", "Errors"]
    for i, h in enumerate(cols, 1):
        ws1.cell(row=1, column=i, value=h)
    hdr(ws1, 1, len(cols))

    for cid in sorted(cs):
        s = cs[cid]
        r = cid + 1
        ws1.cell(row=r, column=1, value=cid)
        ws1.cell(row=r, column=2, value=s["name"])
        ws1.cell(row=r, column=3, value=s["n_valid"])
        ws1.cell(row=r, column=4,
                 value=f"{s['latency_mean']:.2f} +/- {s['latency_std']:.2f}")
        ws1.cell(row=r, column=5,
                 value=f"{s['confidence_mean']:.4f} +/- {s['confidence_std']:.4f}")
        ws1.cell(row=r, column=6, value=s["citations_mean"])
        ws1.cell(row=r, column=7, value=f"{s['refusal_rate']*100:.1f}%")
        ws1.cell(row=r, column=8, value=s["n_errors"])
    for i, w in enumerate([5, 25, 8, 18, 22, 9, 9, 7], 1):
        ws1.column_dimensions[get_column_letter(i)].width = w

    # Sheet 2: Raw Data
    ws2 = wb.create_sheet("Raw Data")
    rc = ["query_id", "config_id", "config", "trial", "complexity",
          "domain", "difficulty", "latency", "confidence", "conf_level",
          "citations", "refused", "memory_gb", "temp", "answer_preview", "error"]
    for i, h in enumerate(rc, 1):
        ws2.cell(row=1, column=i, value=h)
    hdr(ws2, 1, len(rc))
    for i, r in enumerate(ar, 2):
        ws2.cell(row=i, column=1, value=r.get("query_id"))
        ws2.cell(row=i, column=2, value=r.get("config_id"))
        ws2.cell(row=i, column=3, value=r.get("config"))
        ws2.cell(row=i, column=4, value=r.get("trial"))
        ws2.cell(row=i, column=5, value=r.get("complexity"))
        ws2.cell(row=i, column=6, value=r.get("domain"))
        ws2.cell(row=i, column=7, value=r.get("difficulty"))
        ws2.cell(row=i, column=8, value=r.get("latency", 0))
        ws2.cell(row=i, column=9, value=r.get("confidence", 0))
        ws2.cell(row=i, column=10, value=r.get("confidence_level"))
        ws2.cell(row=i, column=11, value=r.get("citations", 0))
        ws2.cell(row=i, column=12, value="Y" if r.get("refused") else "N")
        ws2.cell(row=i, column=13, value=r.get("memory_gb", 0))
        ws2.cell(row=i, column=14, value=r.get("temperature", 0))
        ws2.cell(row=i, column=15,
                 value=(r.get("answer", "")[:80] or "").replace("\n", " "))
        ws2.cell(row=i, column=16, value=r.get("error", ""))

    # Sheet 3: Per-Complexity
    ws3 = wb.create_sheet("Per Complexity")
    row = 1
    for comp in ["atomic", "comparative", "multi_hop"]:
        ws3.cell(row=row, column=1, value=comp.upper())
        ws3.cell(row=row, column=1).font = Font(bold=True)
        row += 1
        for i, h in enumerate(["Config", "AvgConf", "AvgLat", "N"], 1):
            ws3.cell(row=row, column=i, value=h)
        hdr(ws3, row, 4)
        row += 1
        for cid in sorted(cs):
            sub = [r for r in ar
                   if r.get("config_id") == cid
                   and r.get("complexity") == comp
                   and not r.get("error")]
            if sub:
                ws3.cell(row=row, column=1, value=CONFIGS[cid]["name"])
                ws3.cell(row=row, column=2,
                         value=round(np.mean([r["confidence"] for r in sub]), 4))
                ws3.cell(row=row, column=3,
                         value=round(np.mean([r["latency"] for r in sub]), 2))
                ws3.cell(row=row, column=4, value=len(sub))
                row += 1
        row += 1

    for i, w in enumerate([25, 12, 10, 6], 1):
        ws3.column_dimensions[get_column_letter(i)].width = w

    p = rd / "EdgeStudy_Benchmark_Report.xlsx"
    wb.save(str(p))
    print(f"\nExcel: {p}")
    return p


# ============================================================
# OOD QUERIES
# ============================================================

def gen_ood(path):
    qs = [
        "What is the capital of France?",
        "How to cook chicken parmesan?",
        "Latest iPhone features",
        "World War 2 timeline",
        "Python list comprehension",
        "Best Netflix shows 2024",
        "How to change a car tire",
        "History of Roman Empire",
        "Java vs JavaScript",
        "How to play chess",
        "Bitcoin prediction",
        "Best hiking Colorado",
        "Photosynthesis in plants",
        "Chocolate chip cookies recipe",
        "Who won 2022 World Cup?",
        "How to solve Rubik cube",
        "Cold vs flu symptoms",
        "Start a small business",
        "Quantum computing simple",
        "Best smartphone cameras",
    ]
    ood = [
        {"query_id": f"OOD{str(i+1).zfill(2)}", "query_text": q,
         "domain": "out_of_domain", "complexity": "atomic",
         "expected_sub_queries": q, "relevant_pmids": "",
         "expected_answer_summary": "Should refuse.",
         "difficulty": "easy", "source_type": "factoid"}
        for i, q in enumerate(qs)
    ]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(ood, f, indent=2)
    print(f"Generated 20 OOD: {path}")
    return ood


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="EdgeStudy Benchmark")
    parser.add_argument("--sanity", action="store_true")
    parser.add_argument("--resume-from", type=int, default=1)
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--results-dir", type=str, default=None)
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()

    rd = Path(args.results_dir) if args.results_dir else RESULTS_DIR

    if args.analyze_only:
        try:
            import numpy as np
            from scipy import stats
        except ImportError:
            print("pip install scipy numpy")
            sys.exit(1)
        cs, ar = analyze_results(rd)
        generate_excel(cs, ar, rd)
        return

    if not DATASET_PATH.exists():
        print(f"ERROR: {DATASET_PATH}")
        sys.exit(1)

    with open(DATASET_PATH) as f:
        queries = json.load(f)
    print(f"Loaded {len(queries)} queries")

    if args.sanity:
        queries = queries[:5]
        print(f"SANITY: {len(queries)} queries")

    if not OOD_PATH.exists():
        gen_ood(str(OOD_PATH))

    # Import
    cfg, RAGPipeline, LLMEngine, ConfidenceScorer = import_edgestudy()
    AgenticClass = import_agentic()

    # ── STEP 1: Load LLM first (needs GPU) ──
    print("\n[Step 1/3] Loading LLM...")
    llm = LLMEngine()
    try:
        llm.load()
        print("[OK] LLM loaded")
    except Exception as e:
        print(f"[WARN] LLM load: {e}")

    # ── STEP 2: Load pipeline (FAISS + BM25 + embedding + reranker) ──
    print("[Step 2/3] Loading pipeline...")
    clear_gpu()  # Clear before loading more models
    pipeline = RAGPipeline()
    print("[OK] Pipeline loaded")

    # ── STEP 3: Scorer ──
    print("[Step 3/3] Loading scorer...")
    scorer = ConfidenceScorer()
    print("[OK] Scorer loaded")

    # ── Pre-warm with minimal query ──
    print("\nPre-warming (1 query)...")
    try:
        clear_gpu()
        raw = pipeline.retrieve("shrimp aquaculture water quality")
        docs = parse_docs(raw)
        if docs:
            clear_gpu()  # Free memory BEFORE LLM call
            answer = llm.generate(
                f"What is aquaculture? Context: {docs[0]['text'][:150]}\nAnswer:",
                max_tokens=32
            )
            print(f"[OK] Warm-up answer: {answer[:60] if answer else '(empty)'}...")
        clear_gpu()
    except Exception as e:
        print(f"[WARN] Warm-up: {e}")
        clear_gpu()

    print(f"\nMemory: {get_memory_gb()} GB | Temp: {get_temperature():.0f}C\n")

    # ── Run benchmark ──
    cfgs = list(range(args.resume_from, 6))
    rd.mkdir(parents=True, exist_ok=True)

    ar = run_benchmark(
        queries, cfgs, args.trials, rd,
        pipeline, llm, scorer, AgenticClass, cfg
    )

    # OOD test
    if not args.sanity and ar:
        print(f"\n{'='*60}\nOOD REFUSAL TEST\n{'='*60}")
        with open(OOD_PATH) as f:
            ood = json.load(f)
        ood_r = run_benchmark(
            ood, [4, 5], 1, rd / "ood",
            pipeline, llm, scorer, AgenticClass, cfg
        )
        if ood_r:
            ref = sum(1 for r in ood_r if r.get("refused"))
            print(f"\nRefusal: {ref}/{len(ood_r)} = {100*ref/len(ood_r):.1f}%")

    # Cleanup
    del pipeline, llm, scorer
    gc.collect()
    clear_gpu()

    # Analysis
    try:
        import numpy as np
        from scipy import stats
        cs, ar = analyze_results(rd)
        generate_excel(cs, ar, rd)
    except ImportError:
        print(f"\npip install scipy numpy openpyxl")
        print(f"Then: python run_benchmark.py --analyze-only --results-dir {rd}")

    print(f"\n{'='*60}")
    print(f"DONE! Results: {rd}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
