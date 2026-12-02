"""California Housing profile."""

from .base import DatasetProfile


FEATURES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude",
]

DISPLAY = {
    "MedInc": "Median Income",
    "HouseAge": "House Age",
    "AveRooms": "Average Rooms",
    "AveBedrms": "Average Bedrooms",
    "Population": "Population",
    "AveOccup": "Average Occupancy",
    "Latitude": "Latitude",
    "Longitude": "Longitude",
}


def _fmt_usd(v: float) -> str:
    return f"${v * 100_000:,.0f}"


def _bedrooms_le_rooms(block) -> bool:
    """Domain rule: a counterfactual cannot have more bedrooms than rooms."""
    rooms = next((c["to"] for c in block.changes if c["feature"] == "AveRooms"), None)
    beds = next((c["to"] for c in block.changes if c["feature"] == "AveBedrms"), None)
    return rooms is None or beds is None or beds <= rooms


CALIFORNIA = DatasetProfile(
    name="California Housing",
    feature_names=FEATURES,
    feature_display=DISPLAY,
    target_name="target",
    target_label="value",
    format_target=_fmt_usd,
    features_to_vary=["AveRooms", "AveBedrms"],
    permitted_ranges={
        "AveRooms": [3.0, 7.5],
        "AveBedrms": [1.0, 3.5],
    },
    cf_raise_offset=(0.15, 0.45),
    cf_lower_offset=(-0.45, -0.15),
    cf_min_value=0.15,
    cf_max_value=5.0,
    cf_total=2,
    num_top_factors=5,
    property_noun="property",
    feature_narrative_verbs={},
    domain_constraints=[_bedrooms_le_rooms],
)