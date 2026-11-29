"""Load California Housing, split, and train a black-box model."""

import pandas as pd
import shap
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

from config import (
    FEATURE_NAMES, RANDOM_STATE, TEST_SIZE,
    N_ESTIMATORS, MAX_DEPTH, SHAP_BACKGROUND_SIZE,
)


def load_and_train():
    """Returns a bundle of everything downstream code needs."""
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame.rename(columns={"MedHouseVal": "target"})
    X, y = df[FEATURE_NAMES], df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    model = RandomForestRegressor(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    background = shap.sample(X_train, SHAP_BACKGROUND_SIZE, random_state=RANDOM_STATE)

    # Full training frame is needed for DiCE's Data object
    train_full = pd.concat([X_train, y_train], axis=1)

    return {
        "model": model,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "background": background,
        "train_full": train_full,
    }