"""The Explanation Schema — the rigid contract between engine and UI."""

from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class PredictionBlock:
    value: float
    display_value: str


@dataclass
class KeyFactor:
    feature: str
    display_name: str
    shap_value: float
    direction: str           # "increases" | "decreases"
    raw_value: float
    percentile: Optional[float] = None


@dataclass
class CounterfactualBlock:
    changes: list[dict]               # [{"feature": str, "from": float, "to": float}]
    new_prediction: float
    narrative: str
    direction: str = "raise"          # "raise" | "lower"


@dataclass
class ExplanationSchema:
    schema_version: str = "1.1"
    prediction: Optional[PredictionBlock] = None
    summary_narrative: str = ""
    key_factors: list[KeyFactor] = field(default_factory=list)
    counterfactuals: list[CounterfactualBlock] = field(default_factory=list)
    lime_weights: list[dict] = field(default_factory=list)
    available_actions: list[str] = field(
        default_factory=lambda: ["explain_more", "what_if", "show_raw_shap"]
    )

    def to_dict(self):
        return asdict(self)