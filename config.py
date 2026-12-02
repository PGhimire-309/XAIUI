"""Runtime configuration. """

# Model / training
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_ESTIMATORS = 100
MAX_DEPTH = 12
SHAP_BACKGROUND_SIZE = 100

# CF search timeouts (seconds)
CF_GENETIC_TIMEOUT = 20
CF_RANDOM_TIMEOUT = 10

# UI
SERVER_PORT = 7860