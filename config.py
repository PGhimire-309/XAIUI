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
FEATURES_TO_VARY = ["AveRooms", "AveBedrms"]

# Realistic bounds for each variable feature.
PERMITTED_RANGES = {
    "AveRooms":  [3.0, 7.5],   # cap at a plausible renovation
    "AveBedrms": [1.0, 3.5],   # 1–4 bedrooms
}

# How far from the current prediction the "what-if" target should aim.
CF_LOWER_OFFSET = (-0.20, -0.05)   # aim for -$5k to -$20k
CF_RAISE_OFFSET = (0.05, 0.20)

CF_MAX_VALUE = 5.0
CF_MIN_VALUE = 0.15
CF_TOTAL = 3
CF_GENETIC_TIMEOUT = 25  
CF_RANDOM_TIMEOUT=25

# --- UI ---
NUM_TOP_FACTORS = 5
APP_TITLE = "California Housing — Explanation Layer"
SERVER_PORT = 7860