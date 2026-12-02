

from engine.schema import ExplanationSchema
from profiles.base import DatasetProfile
from ui.components import (
    factors_to_markdown, counterfactuals_to_markdown,
    lime_to_markdown, raw_shap_to_markdown,
)


def explain_instance(idx, engine, X_test, y_test, profile: DatasetProfile):
    idx = int(idx)
    instance_df = X_test.iloc[[idx]].copy()
    ground_truth = float(y_test.iloc[idx])
    schema = engine.generate(instance_df)

    pred_val = schema.prediction.value
    pred_display = schema.prediction.display_value
    truth_display = profile.format_target(ground_truth)
    diff = pred_val - ground_truth
    diff_display = profile.format_target(abs(diff))
    sign = "+" if diff >= 0 else "−"
    pct = abs(diff / ground_truth * 100) if ground_truth else 0.0

    if pct < 10:
        colour = "#2e7d32"
    elif pct < 25:
        colour = "#ef6c00"
    else:
        colour = "#c62828"

    prediction_md = (
        f"### Predicted {profile.target_label.title()}: "
        f"<span style='font-size:2em;font-weight:700;color:#1a5c9e'>"
        f"{pred_display}</span>"
        f"<br>"
        f"<span style='color:#555'>"
        f"Actual recorded value (ground truth): <b>{truth_display}</b>"
        f"&nbsp;&nbsp;·&nbsp;&nbsp;"
        f"Model error: "
        f"<span style='color:{colour};font-weight:600'>"
        f"{sign}{diff_display} ({pct:.1f}%)</span>"
        f"</span>"
    )

    return (
        prediction_md,
        schema.summary_narrative,
        factors_to_markdown(schema.key_factors, profile),
        counterfactuals_to_markdown(schema.counterfactuals, profile),
        lime_to_markdown(schema.lime_weights),
        raw_shap_to_markdown(schema),
        schema,
    )


def answer_followup(question: str, schema: ExplanationSchema,
                    profile: DatasetProfile) -> str:
    if schema is None:
        return "Please explain an instance first, then ask a follow-up."

    q = question.lower().strip()

    if any(w in q for w in ["why", "reason", "factor", "influence"]):
        top = schema.key_factors[:3]
        bullets = "\n".join(
            f"- **{kf.display_name}** "
            f"({'raises' if kf.shap_value > 0 else 'lowers'} the prediction "
            f"by {abs(kf.shap_value):.3f})"
            for kf in top
        )
        return (
            f"The predicted {profile.target_label} of "
            f"{schema.prediction.display_value} is driven mainly by:\n\n{bullets}\n\n"
            "These are the features with the largest contributions for this instance."
        )

    if any(w in q for w in ["what if", "change", "counterfactual",
                            "lower", "higher", "improve", "increase", "decrease"]):
        if not schema.counterfactuals:
            return "No counterfactual scenarios are available for this instance."
        return (
            "Here are hypothetical, realistically-constrained scenarios:\n\n"
            + counterfactuals_to_markdown(schema.counterfactuals, profile)
        )

    if any(w in q for w in ["confidence", "sure", "accurate", "trust"]):
        return (
            "This is a model estimate based on historical patterns. "
            "It should be treated as one input to a decision, not a guarantee. "
            "The explanation shows which factors drove this particular prediction, "
            "but it does not prove causation."
        )

    if any(w in q for w in ["lime", "another method", "local"]):
        if not schema.lime_weights:
            return "LIME explanations are not available for this instance."
        return (
            "LIME provides a different local approximation of the model:\n\n"
            + lime_to_markdown(schema.lime_weights)
        )

    return (
        "I can answer questions about:\n"
        "- **Why** the model made this prediction\n"
        "- **What would change** the prediction (counterfactuals)\n"
        "- **Confidence** and limitations\n"
        "- **LIME** local explanations\n\n"
        "Try rephrasing, or use the suggested questions below."
    )