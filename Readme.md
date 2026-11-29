# California Housing — Explanation Layer Demo

A two-layer XAI system:

1. **Explanation Engine** — model-agnostic orchestration of SHAP, LIME, and DiCE
   counterfactuals, producing a versioned, JSON-serializable `ExplanationSchema`.
2. **Context-aware UI** — Gradio frontend with explanation cards, progressive
   disclosure, and conversational follow-ups.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # optional — add OPENAI_API_KEY for LLM narratives