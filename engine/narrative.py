"""Narrative generation with graceful fallback.

Strategy:
    1. If OPENAI_API_KEY is set, ask an OpenAI-compatible LLM for a 2-sentence summary.
    2. Otherwise (or on any failure), use a deterministic template that is
       grounded in the SHAP values — always safe, always offline.
"""

import os

from config import FEATURE_DISPLAY


def _fmt_usd(v: float) -> str:
    return f"${v * 100_000:,.0f}"


def _template_narrative(pred_value: float, key_factors) -> str:
    if not key_factors:
        return f"The model predicts a value of {_fmt_usd(pred_value)}."

    top = key_factors[0]
    direction = "raises" if top.shap_value > 0 else "lowers"
    sentences = [
        f"The model predicts a value of {_fmt_usd(pred_value)}.",
        f"The most influential factor is {top.display_name}, which {direction} the prediction.",
    ]
    if len(key_factors) > 1:
        second = key_factors[1]
        d2 = "raises" if second.shap_value > 0 else "lowers"
        sentences.append(
            f"Another important factor is {second.display_name}, which {d2} it."
        )
    sentences.append(
        "This is a model estimate based on historical patterns; "
        "it should be treated as one input to a decision, not a final answer."
    )
    return " ".join(sentences)


#def _llm_narrative(pred_value: float, key_factors) -> str:
    """Optional: only called if OPENAI_API_KEY is set."""
    from openai import OpenAI

    client = OpenAI(
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.environ.get("OPENAI_BASE_URL") or None,
    )
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

    factors_text = "\n".join(
        f"- {kf.display_name}: SHAP {kf.shap_value:+.3f} "
        f"({'raises' if kf.shap_value > 0 else 'lowers'} the prediction)"
        for kf in key_factors
    )

    prompt = (
        "You are explaining a house price prediction to a non-technical person. "
        "Write exactly 2 sentences. Do not use ML jargon like 'SHAP' or 'feature'. "
        "Be factual — do not invent values.\n\n"
        f"Predicted price: {_fmt_usd(pred_value)}\n"
        f"Key factors:\n{factors_text}"
    )

    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=120,
    )
    return resp.choices[0].message.content.strip()
#

def generate_summary(pred_value: float, key_factors) -> str:
    """Public entry point. Tries LLM, falls back to template."""
    if 1==1:
        try:
            return _template_narrative(pred_value, key_factors)
        except Exception as e:
            print(f"[narrative] LLM failed, using template: {e}")
    return _template_narrative(pred_value, key_factors)


def counterfactual_narrative(changes, new_pred):
    """Small deterministic narrative for a single counterfactual."""
    parts = []
    for ch in changes:
        label = FEATURE_DISPLAY.get(ch["feature"], ch["feature"])
        parts.append(f"{label} from {ch['from']:.1f} to {ch['to']:.1f}")
    return (
        f"If {', '.join(parts)}, the predicted value becomes {_fmt_usd(new_pred)}."
    )