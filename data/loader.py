

import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

from config import (
    RANDOM_STATE, TEST_SIZE, N_ESTIMATORS, MAX_DEPTH, SHAP_BACKGROUND_SIZE,
)
from profiles.base import DatasetProfile


def load_and_train(load_fn, profile: DatasetProfile, model=None) -> dict:

    df = load_fn()
    X = df[profile.feature_names]
    y = df[profile.target_name]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    if model is None:
        model = RandomForestRegressor(
            n_estimators=N_ESTIMATORS,
            max_depth=MAX_DEPTH,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    model.fit(X_train, y_train)

    background = shap.sample(X_train, SHAP_BACKGROUND_SIZE, random_state=RANDOM_STATE)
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