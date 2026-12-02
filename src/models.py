"""Train/tune/evaluate Linear Regression and Random Forest with a time-aware split."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import N_SPLITS, RANDOM_STATE, TEST_FRACTION
from features import FEATURE_COLS


def time_split(data: pd.DataFrame):
    """Chronological split. NEVER shuffle time series."""
    cut = int(len(data) * (1 - TEST_FRACTION))
    return data.iloc[:cut], data.iloc[cut:]


def directional_accuracy(y_true, y_pred) -> float:
    return float(np.mean(np.sign(y_true) == np.sign(y_pred)))


def evaluate(name, y_true, y_pred) -> dict:
    return {
        "model": name,
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "directional_acc": directional_accuracy(y_true, y_pred),
    }


def fit_models(train: pd.DataFrame):
    X, y = train[FEATURE_COLS], train["target_ret"]
    cv = TimeSeriesSplit(n_splits=N_SPLITS)

    lin = Pipeline([("scale", StandardScaler()), ("m", Ridge())])
    lin_search = GridSearchCV(
        lin, {"m__alpha": [0.1, 1, 10, 100, 1000]},
        cv=cv, scoring="neg_mean_squared_error", n_jobs=-1,
    ).fit(X, y)

    rf = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)
    rf_search = GridSearchCV(
        rf,
        {"n_estimators": [200], "max_depth": [3, 5, 8], "min_samples_leaf": [20, 50]},
        cv=cv, scoring="neg_mean_squared_error", n_jobs=-1,
    ).fit(X, y)

    return lin_search, rf_search


def compare_models(train, test, lin_search, rf_search) -> pd.DataFrame:
    y_test = test["target_ret"].values
    preds = {
        "Baseline (predict 0 / always up)": np.full(len(test), train["target_ret"].mean()),
        "Ridge (linear)": lin_search.predict(test[FEATURE_COLS]),
        "Random Forest": rf_search.predict(test[FEATURE_COLS]),
    }
    rows = [evaluate(n, y_test, p) for n, p in preds.items()]
    # Baseline "always up" directional accuracy = share of up days in test
    rows[0]["directional_acc"] = float(np.mean(y_test > 0))
    return pd.DataFrame(rows).set_index("model"), preds
