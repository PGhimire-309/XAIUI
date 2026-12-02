
from engine.schema import ExplanationSchema
from profiles.base import DatasetProfile


def factors_to_markdown(key_factors, profile: DatasetProfile) -> str:
    if not key_factors:
        return "_No factors available._"

    lines = [
        f"_Values below describe **this specific {profile.property_noun}**. "
        "The percentile shows where it sits within the training population._",
        "",
        "| Factor | Effect on Prediction | This Instance | Population Percentile |",
        "|---|---|---|---|",
    ]
    for kf in key_factors:
        arrow = " raises" if kf.shap_value > 0 else " lowers"
        pct = f"{kf.percentile:.0f}th" if kf.percentile is not None else "—"
        display_val = profile.format_feature(kf.feature, kf.raw_value)
        lines.append(
            f"| **{kf.display_name}** | {arrow} ({kf.shap_value:+.3f}) | "
            f"{display_val} | {pct} |"
        )
    return "\n".join(lines)


def counterfactuals_to_markdown(cfs, profile: DatasetProfile) -> str:
    if not cfs:
        return (
            "No counterfactual scenarios could be generated for this instance. "
            "This can happen when the prediction is already near the achievable "
            "bounds given the permitted feature ranges."
        )

    raise_cfs = [cf for cf in cfs if cf.direction == "raise"]
    lower_cfs = [cf for cf in cfs if cf.direction == "lower"]

    parts = []

    if raise_cfs:
        parts.append(f"** To increase the predicted {profile.target_label}:**")
        for i, cf in enumerate(raise_cfs, 1):
            parts.append(f"{i}. {cf.narrative}")
    else:
        parts.append(
            f"** To increase the predicted {profile.target_label}:** "
            "No scenarios found within the permitted feature ranges._"
        )

    if lower_cfs:
        parts.append(f"** To decrease the predicted {profile.target_label}:**")
        for i, cf in enumerate(lower_cfs, 1):
            parts.append(f"{i}. {cf.narrative}")
    else:
        parts.append(
            f"** To decrease the predicted {profile.target_label}:** "
            "No plausible scenarios found. The prediction is already near the "
            "floor achievable by changing only actionable features._\n\n"
            "Contextual features dominate this prediction but cannot be changed "
            "They appear under SHAP key factors, not as counterfactuals."
        )

    return "\n\n".join(parts)


def lime_to_markdown(lime_weights) -> str:
    if not lime_weights:
        return "_LIME explanation unavailable._"
    lines = ["| Condition | Weight |", "|---|---|"]
    for lw in lime_weights:
        lines.append(f"| {lw['feature']} | {lw['weight']:+.4f} |")
    return "\n".join(lines)


def raw_shap_to_markdown(schema: ExplanationSchema) -> str:
    lines = ["| Feature | Contribution |", "|---|---|"]
    for kf in schema.key_factors:
        lines.append(f"| {kf.feature} | {kf.shap_value:+.6f} |")
    return "\n".join(lines)