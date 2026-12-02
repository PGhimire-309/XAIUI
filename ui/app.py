"""Builds and returns the Gradio Blocks app."""

import gradio as gr

from config import (
    APP_TITLE, SERVER_PORT, FEATURES_TO_VARY, PERMITTED_RANGES,
    FEATURE_DISPLAY,
)
from ui.handlers import explain_instance, answer_followup


CSS = """
.explanation-card {
    border: 1px solid #e0e0e0;
    border-radius: 12px;
    padding: 20px;
    background: #fafafa;
}
"""


def build_app(engine, X_test, y_test):
    with gr.Blocks(css=CSS, title=APP_TITLE) as demo:
        gr.Markdown(f"""
        # 🏠 {APP_TITLE}
        A rigid **Explanation Engine** (SHAP + LIME + DiCE + narrative) behind a
        context-aware UI with explanation cards, progressive disclosure,
        and conversational follow-ups.

        Counterfactuals are generated under **realistic constraints**:
        only *{', '.join(FEATURE_DISPLAY[f] for f in FEATURES_TO_VARY)}* can vary,
        within permitted ranges.
        """)

        schema_state = gr.State(value=None)

        with gr.Row():
            idx = gr.Slider(
                minimum=0, maximum=len(X_test) - 1, step=1, value=0,
                label="Select a test instance",
            )
            explain_btn = gr.Button("Explain This Instance", variant="primary")

        with gr.Group(elem_classes="explanation-card"):
            prediction_md = gr.Markdown("### Select an instance and click **Explain**.")

            with gr.Accordion("📖 Summary Explanation", open=True):
                summary_md = gr.Markdown("")

            with gr.Accordion("🔍 Why this prediction? (Key Factors)", open=True):
                factors_md = gr.Markdown("")

            with gr.Accordion("🔄 What would change it? (Counterfactuals)", open=True):
                cfs_md = gr.Markdown("")

            with gr.Accordion("🧪 LIME Local Explanation (technical)", open=False):
                lime_md = gr.Markdown("")

            with gr.Accordion("📊 Raw SHAP Values (technical)", open=False):
                raw_shap_md = gr.Markdown("")

        gr.Markdown("---\n### 💬 Ask a follow-up question")
        with gr.Row():
            followup = gr.Textbox(
                placeholder="e.g. Why is the value so high? What if the income were lower?",
                label="Your question",
                scale=4,
            )
            ask_btn = gr.Button("Ask", scale=1)

        answer_md = gr.Markdown("")

        gr.Examples(
            examples=[
                ["Why is the value so high?"],
                ["What if the median income were higher?"],
                ["How confident is this prediction?"],
                ["Show me the LIME explanation."],
            ],
            inputs=followup,
        )

        def on_explain(i):
            return explain_instance(i, engine, X_test, y_test)

        explain_btn.click(
            fn=on_explain,
            inputs=[idx],
            outputs=[
                prediction_md, summary_md, factors_md,
                cfs_md, lime_md, raw_shap_md, schema_state,
            ],
        )

        def on_ask(q, s):
            return answer_followup(q, s)

        ask_btn.click(fn=on_ask, inputs=[followup, schema_state], outputs=[answer_md])
        followup.submit(fn=on_ask, inputs=[followup, schema_state], outputs=[answer_md])

    return demo