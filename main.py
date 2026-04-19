"""
EdgeStudy Academic Writing Assistant — Main Entry Point.

Usage:
    python main.py                              # Launch Gradio UI
    python main.py --build-index                # Build FAISS + BM25 index
    python main.py --draft "effect of salinity" --section introduction
    python main.py --paraphrase "your text..."
    python main.py --review "water quality management"
    python main.py --ask "what is optimal DO?"
    python main.py --evaluate                   # Run RAG evaluation
    python main.py --evaluate --quick
"""

import argparse
import json
from core import EdgeStudyAssistant
from ui.interface import build_gradio_app
from pipeline.rag_pipeline import RAGPipeline
from config import (
    BASE_DIR, DOCS_DIR, INDEX_DIR, MODELS_DIR,
    LLM_GGUF_PATH, WHISPER_MODEL_SIZE, PIPER_MODEL_PATH,
)


def run_evaluation(args):
    """Run RAG evaluation."""
    from pipeline.evaluator import RAGEvaluator, TestCase

    if args.no_llm_judge:
        import config
        config.EVAL_LLM_JUDGE = False

    if args.test_file:
        with open(args.test_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        test_cases = [
            TestCase(
                question=item["question"],
                expected_answer=item.get("expected_answer"),
                expected_sources=item.get("expected_sources"),
                category=item.get("category", "general"),
            )
            for item in data
        ]
    else:
        test_cases = [
            TestCase(question="What is the optimal dissolved oxygen for shrimp ponds?",
                     category="water_quality"),
            TestCase(question="How does pH affect shrimp growth?",
                     category="water_quality"),
            TestCase(question="What causes WSSV in shrimp?",
                     category="disease"),
            TestCase(question="How can Vibrio harveyi be prevented?",
                     category="disease"),
            TestCase(question="What is biofloc technology?",
                     category="management"),
            TestCase(question="What protein level is recommended in shrimp feed?",
                     category="nutrition"),
            TestCase(question="What stocking density for intensive farming?",
                     category="management"),
            TestCase(question="What is the capital of Indonesia?",
                     category="out_of_domain"),
        ]

    if args.quick:
        test_cases = test_cases[:3]

    print("🔧 Initializing...")
    assistant = EdgeStudyAssistant()
    print(f" Evaluating {len(test_cases)} questions...\n")

    evaluator = RAGEvaluator(assistant)
    report = evaluator.evaluate_dataset(test_cases, verbose=True)
    fp = evaluator.save_report(report, name="eval")
    print(f"\n Report: {fp}")


def main():
    parser = argparse.ArgumentParser(
        description="EdgeStudy Academic Writing Assistant",
    )

    # Index
    parser.add_argument("--build-index", action="store_true",
                        help="Build FAISS + BM25 index")

    # Writing modes (CLI)
    parser.add_argument("--draft", type=str, metavar="TOPIC",
                        help="Generate paper draft about TOPIC")
    parser.add_argument("--section", type=str, default="general",
                        choices=["introduction", "methods", "results",
                                 "discussion", "general"],
                        help="Paper section for --draft")
    parser.add_argument("--paraphrase", type=str, metavar="TEXT",
                        help="Paraphrase and improve TEXT")
    parser.add_argument("--review", type=str, metavar="TOPIC",
                        help="Generate literature review about TOPIC")
    parser.add_argument("--ask", type=str, metavar="QUESTION",
                        help="Ask a question")

    # Evaluation
    parser.add_argument("--evaluate", action="store_true",
                        help="Run RAG evaluation")
    parser.add_argument("--test-file", type=str, metavar="JSON")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--no-llm-judge", action="store_true")

    # Fine-tune
    parser.add_argument("--fine-tune", type=str, metavar="JSONL")
    parser.add_argument("--epochs", type=int, default=3)

    # UI
    parser.add_argument("--port", type=int, default=7862)
    parser.add_argument("--share", action="store_true")

    args = parser.parse_args()

    for d in [MODELS_DIR, DOCS_DIR, INDEX_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    # -- Build index --
    if args.build_index:
        rag = RAGPipeline()
        n = rag.build_index()
        print(f"Done. Indexed {n} chunks (FAISS + BM25) from {DOCS_DIR}")
        return

    # -- CLI: Draft --
    if args.draft:
        assistant = EdgeStudyAssistant()
        result = assistant.draft(args.draft, section=args.section)
        print(result)
        return

    # -- CLI: Paraphrase --
    if args.paraphrase:
        assistant = EdgeStudyAssistant()
        result = assistant.paraphrase(args.paraphrase)
        print(result)
        return

    # -- CLI: Literature Review --
    if args.review:
        assistant = EdgeStudyAssistant()
        result = assistant.review(args.review)
        print(result)
        return

    # -- CLI: Q&A --
    if args.ask:
        assistant = EdgeStudyAssistant()
        result = assistant.ask(args.ask)
        print(result)
        return

    # -- Evaluation --
    if args.evaluate:
        run_evaluation(args)
        return

    # -- Fine-tune --
    if args.fine_tune:
        from pipeline.fine_tune import run_fine_tuning
        run_fine_tuning(args.fine_tune, epochs=args.epochs)
        return

    # -- Gradio UI --
    print("=" * 60)
    print("  🦐 EdgeStudy Academic Writing Assistant")
    print("     Hybrid Search + Reranking + Confidence")
    print("=" * 60)
    print(f"  Data       : {BASE_DIR.resolve()}")
    print(f"  Documents  : {DOCS_DIR.resolve()}")
    print(f"  LLM        : {LLM_GGUF_PATH}")
    print("=" * 60)

    assistant = EdgeStudyAssistant()
    app = build_gradio_app(assistant)
    app.launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=args.share,
    )


if __name__ == "__main__":
    main()