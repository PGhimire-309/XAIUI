"""Central configuration — the single source of truth for tunables."""

# --- Data / Model ---
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_ESTIMATORS = 100
MAX_DEPTH = 12
SHAP_BACKGROUND_SIZE = 100

# --- Feature metadata ---
FEATURE_NAMES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude",
]

FEATURE_DISPLAY = {
    "MedInc": "Median Income",
    "HouseAge": "House Age",
    "AveRooms": "Average Rooms",
    "AveBedrms": "Average Bedrooms",
    "Population": "Population",
    "AveOccup": "Average Occupancy",
    "Latitude": "Latitude",
    "Longitude": "Longitude",
}

# --- Counterfactual realism ---
# Only these features are allowed to change in a "what-if" scenario.
# You cannot realistically change the latitude of a house.
FEATURES_TO_VARY = ["MedInc", "AveRooms", "AveBedrms", "AveOccup"]

# Realistic bounds for each variable feature.
PERMITTED_RANGES = {
    "MedInc":   [0.5, 15.0],
    "AveRooms": [1.0, 15.0],
    "AveBedrms": [1.0, 5.0],
    "AveOccup": [1.0, 10.0],
}

# How far from the current prediction the "what-if" target should aim.
CF_RAISE_OFFSET = (0.5, 1.5)   # was (0.3, 1.0)
CF_LOWER_OFFSET = (-1.5, -0.5) # was (-1.0, -0.3)
CF_MAX_VALUE = 5.0
CF_MIN_VALUE = 0.15
CF_TOTAL = 3

# --- UI ---
NUM_TOP_FACTORS = 5
APP_TITLE = "California Housing — Explanation Layer"
SERVER_PORT = 7860