

import gradio as gr

from config import SERVER_PORT
from profiles.base import DatasetProfile
from ui.handlers import explain_instance, answer_followup


CSS = """
.explanation-card {
    border: 1px solid #e0e0e0;
    border-radius: 12px;
    padding: 20px;
    background: #fafafa;
}
"""


def build_app(engine, X_test, y_test, profile: DatasetProfile):
    title = f"{profile.name} — Explanation Layer"
    varying = ", ".join(
        profile.feature_display.get(f, f) for f in profile.features_to_vary
    )

    with gr.Blocks(css=CSS, title=title) as demo:
        gr.Markdown(f"""
        # 🧠 {title}
        A rigid **Explanation Engine** (SHAP + LIME + DiCE + narrative) behind a
        context-aware UI with explanation cards, progressive disclosure,
        and conversational follow-ups.

        Counterfactuals are generated under **realistic constraints**:
        only *{varying}* can vary, within permitted ranges.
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

        
        def on_explain(i):
            return explain_instance(i, engine, X_test, y_test, profile)

        explain_btn.click(
            fn=on_explain,
            inputs=[idx],
            outputs=[
                prediction_md, summary_md, factors_md,
                cfs_md, lime_md, raw_shap_md, schema_state,
            ],
        )

        def on_ask(q, s):
            return answer_followup(q, s, profile)


    return demo