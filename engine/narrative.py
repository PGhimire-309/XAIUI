
import os

from profiles.base import DatasetProfile


def _template_narrative(pred_value: float, key_factors, profile: DatasetProfile) -> str:
    formatted = profile.format_target(pred_value)
    if not key_factors:
        return f"The model predicts a {profile.target_label} of {formatted}."

    top = key_factors[0]
    direction = "raises" if top.shap_value > 0 else "lowers"
    sentences = [
        f"The model predicts a {profile.target_label} of {formatted}.",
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


#def _llm_narrative(pred_value: float, key_factors, profile: DatasetProfile) -> str:
    from openai import OpenAI

    client = OpenAI(
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.environ.get("OPENAI_BASE_URL") or None,
    )
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

    factors_text = "\n".join(
        f"- {kf.display_name}: contribution {kf.shap_value:+.3f} "
        f"({'raises' if kf.shap_value > 0 else 'lowers'} the prediction)"
        for kf in key_factors
    )
    prompt = (
        f"You are explaining a {profile.name} model prediction to a non-technical "
        f"person. Write exactly 2 sentences. Do not use ML jargon. "
        f"Be factual — do not invent values.\n\n"
        f"Predicted {profile.target_label}: {profile.format_target(pred_value)}\n"
        f"Key factors:\n{factors_text}"
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=120,
    )
    return resp.choices[0].message.content.strip()


def generate_summary(pred_value, key_factors, profile: DatasetProfile) -> str:
    if os.getenv("OPENAI_API_KEY"):
        try:
            return _template_narrative(pred_value, key_factors, profile)
        except Exception as e:
            print(f"[narrative] LLM failed, using template: {e}")
    return _template_narrative(pred_value, key_factors, profile)


def counterfactual_narrative(changes, new_pred, profile: DatasetProfile) -> str:
    """Build a per-change sentence; honour feature-specific verb templates."""
    parts = []
    for ch in changes:
        feat = ch["feature"]
        label = profile.feature_display.get(feat, feat)
        verb_template = profile.feature_narrative_verbs.get(feat)

        if verb_template:
            parts.append(verb_template.format(
                to=profile.format_feature(feat, ch["to"]),
                **{"from": profile.format_feature(feat, ch["from"])},
            ))
        else:
            parts.append(
                f"{label} from "
                f"{profile.format_feature(feat, ch['from'])} to "
                f"{profile.format_feature(feat, ch['to'])}"
            )

    change_text = "; ".join(parts)
    return (
        f"If {change_text}, the predicted {profile.target_label} becomes "
        f"{profile.format_target(new_pred)}."
    )