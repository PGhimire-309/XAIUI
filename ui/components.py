"""Markdown rendering helpers. Pure functions, no Gradio imports."""

from engine.schema import ExplanationSchema


def factors_to_markdown(key_factors) -> str:
    if not key_factors:
        return "_No factors available._"

    lines = [
        "_Values below describe **this specific property**. "
        "The percentile shows where it sits within the training population._",
        "",
        "| Factor | Effect on Prediction | This Property | Population Percentile |",
        "|---|---|---|---|",
    ]
    for kf in key_factors:
        arrow = "↑ raises" if kf.shap_value > 0 else "↓ lowers"
        pct = f"{kf.percentile:.0f}th" if kf.percentile is not None else "—"
        lines.append(
            f"| **{kf.display_name}** | {arrow} ({kf.shap_value:+.3f}) | "
            f"{kf.raw_value:.2f} | {pct} |"
        )
    return "\n".join(lines)


def counterfactuals_to_markdown(cfs) -> str:
    if not cfs:
        return (
            "_No counterfactual scenarios could be generated for this instance. "
            "This can happen when the prediction is already near the achievable "
            "bounds given the permitted feature ranges._"
        )

    raise_cfs = [cf for cf in cfs if cf.direction == "raise"]
    lower_cfs = [cf for cf in cfs if cf.direction == "lower"]

    parts = []
    if raise_cfs:
        parts.append("**📈 To increase the predicted value:**")
        for i, cf in enumerate(raise_cfs, 1):
            parts.append(f"{i}. {cf.narrative}")
    if lower_cfs:
        parts.append("**📉 To decrease the predicted value:**")
        for i, cf in enumerate(lower_cfs, 1):
            parts.append(f"{i}. {cf.narrative}")

    return "\n\n".join(parts)


def lime_to_markdown(lime_weights) -> str:
    if not lime_weights:
        return "_LIME explanation unavailable._"
    lines = ["| Condition | Weight |", "|---|---|"]
    for lw in lime_weights:
        lines.append(f"| {lw['feature']} | {lw['weight']:+.4f} |")
    return "\n".join(lines)


def raw_shap_to_markdown(schema: ExplanationSchema) -> str:
    lines = ["| Feature | SHAP Value |", "|---|---|"]
    for kf in schema.key_factors:
        lines.append(f"| {kf.feature} | {kf.shap_value:+.6f} |")
    return "\n".join(lines)