"""
Gradio UI — Academic Writing Assistant.

Tabs:
  1. Draft       — Tulis paragraf paper berdasarkan dokumen
  2. Paraphrase  — Perbaiki grammar & gaya akademik
  3. Lit Review   — Literature review dari PDF koleksi
  4. Q&A          — Tanya jawab biasa
  5. Documents    — Manage & rebuild index
  6. Evaluation   — Run eval metrics
"""

from typing import Tuple, Optional
from pathlib import Path
from config import DOCS_DIR
from core import EdgeStudyAssistant


def build_gradio_app(assistant: EdgeStudyAssistant):
    import gradio as gr
    from gradio.themes.base import Base
    from gradio.themes.utils import colors, fonts, sizes

    class ElegantTheme(Base):
        def __init__(self):
            super().__init__(
                primary_hue=colors.sky,
                secondary_hue=colors.emerald,
                neutral_hue=colors.gray,
                spacing_size=sizes.spacing_md,
                radius_size=sizes.radius_lg,
                text_size=sizes.text_md,
                font=(
                    fonts.GoogleFont("Inter"),
                    "ui-sans-serif",
                    "system-ui",
                    "sans-serif",
                ),
            )
            super().set(
                body_background_fill="linear-gradient(135deg, *neutral_50, *neutral_100)",
                body_background_fill_dark="linear-gradient(135deg, *neutral_900, *neutral_800)",
                body_text_color="*neutral_800",
                body_text_color_dark="*neutral_100",
                block_background_fill="white",
                block_background_fill_dark="*neutral_800",
                block_shadow="0 2px 12px rgba(0,0,0,0.08)",
                block_shadow_dark="0 4px 20px rgba(0,0,0,0.25)",
                block_border_width="1px",
                block_border_color="*neutral_200",
                block_border_color_dark="*neutral_700",
                block_radius="16px",
                input_background_fill="white",
                input_background_fill_dark="*neutral_850",
                input_border_color="*neutral_300",
                input_border_color_dark="*neutral_700",
                input_shadow="0 1px 3px rgba(0,0,0,0.05)",
                button_primary_background_fill="linear-gradient(90deg, *primary_500, *primary_600)",
                button_primary_background_fill_hover="linear-gradient(90deg, *primary_400, *primary_500)",
                button_primary_text_color="white",
                button_primary_border_color="transparent",
                button_primary_shadow="0 1px 4px rgba(0,0,0,0.15)",
                button_secondary_background_fill="*neutral_200",
                button_secondary_background_fill_hover="*neutral_300",
                button_secondary_text_color="*neutral_700",
                button_secondary_background_fill_dark="*neutral_700",
                slider_color="*secondary_500",
                slider_color_dark="*secondary_600",
                loader_color="*primary_500",
            )

    # -- Handlers -------------------------------------------------------

    def handle_draft(topic: str, section: str, show_conf: bool) -> str:
        if not topic or not topic.strip():
            return "Please enter a topic to write about."
        section_map = {
            "Introduction": "introduction",
            "Methods": "methods",
            "Results": "results",
            "Discussion": "discussion",
            "General (auto)": "general",
        }
        return assistant.draft(
            topic,
            section=section_map.get(section, "general"),
            show_confidence=show_conf,
        )

    def handle_paraphrase(text: str) -> str:
        if not text or not text.strip():
            return "Please paste the text you want to improve."
        return assistant.paraphrase(text)

    def handle_review(topic: str, show_conf: bool) -> str:
        if not topic or not topic.strip():
            return "Please enter a topic for literature review."
        return assistant.review(topic, show_confidence=show_conf)

    def handle_qa(question: str, show_conf: bool) -> str:
        if not question or not question.strip():
            return "Please enter a question."
        return assistant.ask(question, show_confidence=show_conf)

    def handle_build_index() -> str:
        try:
            n = assistant.rag.build_index()
            return f"Index rebuilt: {n} chunks (FAISS + BM25)."
        except Exception as e:
            return f"Failed: {e}"

    def handle_eval(quick: bool) -> str:
        try:
            from pipeline.evaluator import RAGEvaluator, TestCase
            cases = [
                TestCase(question="What is the optimal dissolved oxygen for shrimp?",
                         category="water_quality"),
                TestCase(question="How does biofloc technology work?",
                         category="management"),
                TestCase(question="What causes WSSV in shrimp?",
                         category="disease"),
                TestCase(question="What is the capital of France?",
                         category="out_of_domain"),
                TestCase(question="What protein level is recommended in shrimp feed?",
                         category="nutrition"),
            ]
            if quick:
                cases = cases[:3]

            evaluator = RAGEvaluator(assistant)
            report = evaluator.evaluate_dataset(cases, verbose=True)
            fp = evaluator.save_report(report, name="ui_eval")

            s = report.summary
            return (
                f"{'='*50}\n"
                f"  RAG EVALUATION REPORT\n"
                f"{'='*50}\n"
                f"  Questions      : {report.total_questions}\n"
                f"{'-'*50}\n"
                f"  Faithfulness   : {s.get('avg_faithfulness',0):.2%}\n"
                f"  Retrieval Rel. : {s.get('avg_retrieval_relevance',0):.2%}\n"
                f"  Answer Rel.    : {s.get('avg_answer_relevance',0):.2%}\n"
                f"  Context Prec.  : {s.get('avg_context_precision',0):.2%}\n"
                f"{'-'*50}\n"
                f"  Confidence Cal.: {s.get('confidence_calibration_rate',0):.2%}\n"
                f"  High Conf %    : {s.get('high_confidence_pct',0):.2%}\n"
                f"  Low Conf %     : {s.get('low_confidence_pct',0):.2%}\n"
                f"{'='*50}\n"
                f"\n  Report: {fp}"
            )
        except Exception as e:
            return f"Evaluation failed: {e}"

    # -- Layout ---------------------------------------------------------

    css = """
        .gradio-container { font-family: 'Inter', system-ui, sans-serif; }
        .output-box { font-size: 0.95em; line-height: 1.7; }
        .mono-box { font-family: monospace; font-size: 0.85em; }
    """

    with gr.Blocks(
        title="EdgeStudy Academic Writing Assistant",
        theme=ElegantTheme(),
        css=css,
    ) as app:
        gr.Markdown(
            "EdgeStudy — Academic Writing Assistant\n"
            "**Shrimp aquaculture research copilot** running on edge hardware.\n"
            "Draft papers, improve grammar, conduct literature reviews — "
            "all grounded in your own research documents."
        )

        # == Tab 1: DRAFT ==
        with gr.Tab("Draft"):
            gr.Markdown(
                "### Write Paper Paragraphs\n"
                "Enter a topic and select the paper section. The assistant "
                "will generate publication-ready paragraphs based on your "
                "uploaded documents."
            )
            with gr.Row():
                draft_topic = gr.Textbox(
                    label="Topic / What to write about",
                    placeholder="e.g. Effect of salinity on L. vannamei growth rate",
                    lines=2,
                )
            with gr.Row():
                draft_section = gr.Dropdown(
                    label="Paper Section",
                    choices=["General (auto)", "Introduction", "Methods",
                             "Results", "Discussion"],
                    value="General (auto)",
                )
                draft_conf = gr.Checkbox(label="Show Confidence", value=True)
            draft_btn = gr.Button("Generate Draft", variant="primary")
            draft_output = gr.Textbox(
                label="Generated Draft",
                lines=15, interactive=False, elem_classes="output-box",
            )
            draft_btn.click(
                fn=handle_draft,
                inputs=[draft_topic, draft_section, draft_conf],
                outputs=[draft_output],
            )

        # == Tab 2: PARAPHRASE ==
        with gr.Tab("Paraphrase"):
            gr.Markdown(
                "### Improve Academic Writing\n"
                "Paste your text below. The assistant will fix grammar, "
                "improve clarity, and elevate the writing style for "
                "peer-reviewed publication."
            )
            para_input = gr.Textbox(
                label="Your Text (paste here)",
                placeholder=(
                    "e.g. The shrimp was cultured in tank with different "
                    "salinity level. We measure the growth every week..."
                ),
                lines=8,
            )
            para_btn = gr.Button("Improve Text", variant="primary")
            para_output = gr.Textbox(
                label="Improved Version",
                lines=12, interactive=False, elem_classes="output-box",
            )
            para_btn.click(
                fn=handle_paraphrase,
                inputs=[para_input],
                outputs=[para_output],
            )

        # == Tab 3: LITERATURE REVIEW ==
        with gr.Tab("Lit Review"):
            gr.Markdown(
                "### Literature Review Generator\n"
                "Enter a topic to synthesize a literature review from your "
                "uploaded PDFs and research notes. The output will be "
                "organized thematically with source attribution."
            )
            rev_topic = gr.Textbox(
                label="Review Topic",
                placeholder="e.g. Water quality management in intensive shrimp ponds",
                lines=2,
            )
            rev_conf = gr.Checkbox(label="Show Confidence", value=True)
            rev_btn = gr.Button("Generate Review", variant="primary")
            rev_output = gr.Textbox(
                label="Literature Review",
                lines=18, interactive=False, elem_classes="output-box",
            )
            rev_btn.click(
                fn=handle_review,
                inputs=[rev_topic, rev_conf],
                outputs=[rev_output],
            )

        # == Tab 4: Q&A ==
        with gr.Tab("Q&A"):
            gr.Markdown(
                "### Quick Questions\n"
                "Ask factual questions about your research documents."
            )
            qa_input = gr.Textbox(
                label="Your Question",
                placeholder="e.g. What is the optimal stocking density for biofloc systems?",
                lines=2,
            )
            qa_conf = gr.Checkbox(label="Show Confidence", value=True)
            qa_btn = gr.Button("Ask", variant="primary")
            qa_output = gr.Textbox(
                label="Answer",
                lines=10, interactive=False, elem_classes="output-box",
            )
            qa_btn.click(
                fn=handle_qa,
                inputs=[qa_input, qa_conf],
                outputs=[qa_output],
            )
            qa_input.submit(
                fn=handle_qa,
                inputs=[qa_input, qa_conf],
                outputs=[qa_output],
            )

        # == Tab 5: DOCUMENTS ==
        with gr.Tab("Documents"):
            gr.Markdown(
                f"### Knowledge Base\n"
                f"Upload your research documents to:\n\n"
                f"`{DOCS_DIR.resolve()}`\n\n"
                f"**Supported:** `.pdf` (papers, textbooks), `.txt` (notes), "
                f"`.md` (markdown notes)\n\n"
                f"After adding documents, click **Rebuild Index** to update "
                f"both FAISS (semantic) and BM25 (keyword) search indexes."
            )
            build_btn = gr.Button("Rebuild Index (FAISS + BM25)", variant="secondary")
            build_status = gr.Textbox(label="Status", interactive=False)
            build_btn.click(fn=handle_build_index, outputs=build_status)

        # == Tab 6: EVALUATION ==
        with gr.Tab(" Evaluation"):
            gr.Markdown(
                "### RAG Evaluation\n"
                "Measure faithfulness, retrieval relevance, and confidence "
                "calibration. Results saved as JSON for your paper."
            )
            eval_quick = gr.Checkbox(label="Quick Mode (3 questions)", value=False)
            eval_btn = gr.Button(" Run Evaluation", variant="primary")
            eval_output = gr.Textbox(
                label="Results", lines=18,
                interactive=False, elem_classes="mono-box",
            )
            eval_btn.click(
                fn=handle_eval,
                inputs=[eval_quick],
                outputs=[eval_output],
            )

    return app