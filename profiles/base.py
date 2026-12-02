

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class DatasetProfile:
    # Identity
    name: str

    # Feature schema
    feature_names: list[str]
    feature_display: dict[str, str]

    # Target schema
    target_name: str                       # column name in the training DataFrame
    target_label: str                      # human label: "value", "risk", "score"
    format_target: Callable[[float], str]  # float → display string

    # Counterfactual configuration
    features_to_vary: list[str]
    permitted_ranges: dict[str, list[float]]
    cf_raise_offset: tuple[float, float]
    cf_lower_offset: tuple[float, float]
    cf_min_value: float
    cf_max_value: float
    cf_total: int = 2

    # Presentation
    num_top_factors: int = 5
    property_noun: str = "property"        # "property", "patient", "customer"
    feature_narrative_verbs: dict[str, str] = field(default_factory=dict)

    # Validation
    domain_constraints: list[Callable] = field(default_factory=list)

    def format_feature(self, feat: str, value: float) -> str:
        """Format a raw feature value for display. Override via subclass if needed."""
        if abs(value) >= 10:
            return f"{value:.1f}"
        if abs(value - round(value, 1)) > 0.001:
            return f"{value:.2f}"
        return f"{value:.1f}"

    def permitted_ranges_for(self, instance_df) -> dict[str, list[float]]:
        """Expand each range to include the instance's actual value.

        Prevents DiCE from being forced to change a feature whose original
        value lies outside the global permitted range.
        """
        ranges = {}
        for feat, (lo, hi) in self.permitted_ranges.items():
            orig = float(instance_df.iloc[0][feat])
            ranges[feat] = [float(min(lo, orig)), float(max(hi, orig))]
        return ranges