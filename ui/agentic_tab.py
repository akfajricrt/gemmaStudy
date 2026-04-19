"""
EdgeStudy v2 — Agentic Tab for Gradio UI
==========================================
CARA PAKAI:
  Copy function add_agentic_tab() ke dalam interface.py Anda,
  lalu panggil di dalam gr.Blocks setelah Tab Evaluation.

  Atau import langsung:
    from ui.agentic_tab import add_agentic_tab
    add_agentic_tab(app)  # di dalam gr.Blocks

File ini TIDAK mengganti interface.py Anda.
File ini MENAMBAH tab baru ke UI yang sudah ada.
"""


def add_agentic_tab():
    """
    Tambahkan tab Agentic Mode ke Gradio UI.

    Panggil di dalam gr.Blocks() di interface.py:

        # Di akhir interface.py, sebelum 'return app'
        from ui.agentic_tab import add_agentic_tab
        add_agentic_tab()
    """
    import gradio as gr
    import json
    import time

    # ============================================================
    # TAB 7: AGENTIC MODE (v2)
    # ============================================================

    with gr.Tab("🔄 Agentic (v2)"):
        gr.Markdown(
            "### Agentic Adaptive RAG (v2)\n"
            "Unlike single-pass mode, this uses **iterative expansion loops** — "
            "the system decomposes your query, searches, expands via citations, "
            "and repeats until confidence is high enough.\n\n"
            "**Best for:** Complex multi-concept questions, literature discovery, "
            "comprehensive reviews."
        )

        with gr.Row():
            with gr.Column(scale=3):
                ag_query = gr.Textbox(
                    label="Research Query",
                    placeholder="e.g. multimodal federated learning for shrimp disease detection",
                    lines=3,
                )
            with gr.Column(scale=1):
                ag_max_iter = gr.Slider(
                    label="Max Iterations",
                    minimum=1, maximum=5, step=1, value=3,
                    info="More iterations = more thorough but slower",
                )
                ag_domain = gr.Dropdown(
                    label="Domain",
                    choices=["shrimp aquaculture", "aquaculture general",
                             "fisheries", "marine biology"],
                    value="shrimp aquaculture",
                )

        ag_btn = gr.Button("🔄 Run Agentic Query", variant="primary", size="lg")

        # Output sections
        with gr.Row():
            with gr.Column():
                ag_answer = gr.Textbox(
                    label="📝 Final Answer",
                    lines=12, interactive=False,
                    elem_classes="output-box",
                )
            with gr.Column():
                ag_meta = gr.Textbox(
                    label="📊 Query Metadata",
                    lines=12, interactive=False,
                    elem_classes="mono-box",
                )

        # Sub-queries display
        ag_subqueries = gr.Textbox(
            label="🔍 Sub-queries Explored",
            lines=4, interactive=False,
        )

        # Confidence trajectory
        ag_confidence = gr.Textbox(
            label="📈 Confidence Trajectory",
            lines=2, interactive=False,
        )

        # Handler
        def handle_agentic(query, max_iter, domain):
            if not query or not query.strip():
                return (
                    "Please enter a research query.",
                    "", "", "",
                )

            try:
                from agents.agentic_graph import EdgeStudyAgenticAssistant

                assistant = EdgeStudyAgenticAssistant()
                result = assistant.query(
                    question=query,
                    domain=domain,
                    max_iterations=int(max_iter),
                )

                # Format answer
                answer = result.get("answer", "No answer generated.")

                # Format metadata
                meta_lines = [
                    f"Iterations used  : {result['iterations_used']}",
                    f"Stop reason      : {result['stop_reason']}",
                    f"Total latency    : {result['total_latency_s']:.2f}s",
                    f"Citations found  : {len(result['citations'])}",
                    "",
                    "Citations:",
                ]
                for c in result.get("citations", [])[:10]:
                    meta_lines.append(f"  - {c}")

                meta = "\n".join(meta_lines)

                # Format sub-queries
                subs = "\n".join(
                    f"  {i}. {sq}"
                    for i, sq in enumerate(result.get("sub_queries", []), 1)
                )

                # Format confidence
                conf_vals = result.get("confidence_trajectory", [])
                if conf_vals:
                    conf_parts = []
                    for i, c in enumerate(conf_vals, 1):
                        label = "LOW" if c < 0.5 else "MED" if c < 0.75 else "HIGH"
                        conf_parts.append(f"Iter {i}: {c:.3f} ({label})")
                    conf = "  →  ".join(conf_parts)
                else:
                    conf = "No confidence data"

                return answer, meta, subs, conf

            except ImportError as e:
                return (
                    f"Import error: {e}\n\n"
                    "Make sure you have:\n"
                    "  pip install langgraph\n"
                    "  agents/__init__.py exists",
                    "", "", "",
                )
            except Exception as e:
                return (
                    f"Error: {e}",
                    "", "", "",
                )

        ag_btn.click(
            fn=handle_agentic,
            inputs=[ag_query, ag_max_iter, ag_domain],
            outputs=[ag_answer, ag_meta, ag_subqueries, ag_confidence],
        )

    # ============================================================
    # TAB 8: V1 vs V2 COMPARISON
    # ============================================================

    with gr.Tab("⚖️ Compare v1/v2"):
        gr.Markdown(
            "### Compare Single-pass (v1) vs Agentic (v2)\n"
            "Run the **same query** on both systems side by side. "
            "This is useful for generating comparison data for your paper."
        )

        cmp_query = gr.Textbox(
            label="Query (same for both systems)",
            placeholder="e.g. optimal dissolved oxygen for shrimp ponds",
            lines=2,
        )
        cmp_btn = gr.Button("⚖️ Run Comparison", variant="primary")

        with gr.Row():
            with gr.Column():
                gr.Markdown("**V1 — Single-pass RAG**")
                cmp_v1_answer = gr.Textbox(
                    label="V1 Answer", lines=10, interactive=False,
                )
                cmp_v1_meta = gr.Textbox(
                    label="V1 Metrics", lines=3, interactive=False,
                )
            with gr.Column():
                gr.Markdown("**V2 — Agentic RAG**")
                cmp_v2_answer = gr.Textbox(
                    label="V2 Answer", lines=10, interactive=False,
                )
                cmp_v2_meta = gr.Textbox(
                    label="V2 Metrics", lines=3, interactive=False,
                )

        def handle_compare(query):
            if not query or not query.strip():
                return "Enter a query.", "", "Enter a query.", ""

            # --- V1 ---
            try:
                from core import EdgeStudyAssistant
                v1 = EdgeStudyAssistant()
                t1 = time.time()
                v1_ans = v1.ask(query, show_confidence=True)
                t1_elapsed = time.time() - t1
                v1_answer = str(v1_ans)
                v1_meta = f"Latency: {t1_elapsed:.2f}s | Iterations: 1"
            except Exception as e:
                v1_answer = f"V1 Error: {e}"
                v1_meta = "Failed"

            # --- V2 ---
            try:
                from agents.agentic_graph import EdgeStudyAgenticAssistant
                v2 = EdgeStudyAgenticAssistant()
                t2 = time.time()
                v2_result = v2.query(question=query, max_iterations=3)
                t2_elapsed = time.time() - t2
                v2_answer = v2_result["answer"]
                v2_meta = (
                    f"Latency: {t2_elapsed:.2f}s | "
                    f"Iterations: {v2_result['iterations_used']} | "
                    f"Citations: {len(v2_result['citations'])} | "
                    f"Confidence: {v2_result['confidence_trajectory']}"
                )
            except Exception as e:
                v2_answer = f"V2 Error: {e}"
                v2_meta = "Failed"

            return v1_answer, v1_meta, v2_answer, v2_meta

        cmp_btn.click(
            fn=handle_compare,
            inputs=[cmp_query],
            outputs=[cmp_v1_answer, cmp_v1_meta, cmp_v2_answer, cmp_v2_meta],
        )