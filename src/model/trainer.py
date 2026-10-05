"""
trainer.py
Config-driven model training. The agent edits train_config.json to change
how the models are trained - this file reads and execute that configuration.

Supports: RandomForest, XGBoost
The agent's exectuor calls retrain() with a modified config dict.

"""

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data.feature_engineer import TARGET_COLUMN, get_feature_columns

DEFAULT_CONFIG = {
    "model_type": "random_forest",
    "n_estimators": 200,
    "max_depth": None,
    "min_samples_leaf": 5,
    "data_window_days": None,
    "sample_weights": "uniform",
    "features_to_drop": [],
    "recency_weight_exp": 0.0,
}
CONFIG_PATH = Path("train_config.json")
MODEL_PATH = Path("model/saved_model.pkl")
HISTORY_PATH = Path("model/performance_history.json")


def save_config(config: dict):
    """
    Save a python config dictionary as a json object with indentation to pretty print.
    Args:
        config: a python dictionary containing the training configuration
    Returns:
        None
    """
    with open(CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=2)
        print(f"[trainer] Config saved: {config}")


def load_config() -> dict:
    """
    load config from CONFIG_PATH which contains the default hyperparameters for training the model. The agent can
    modifiy this config to change the training parameters.

    Note that there is a DEFAULT_CONFIG dictionary that contains the default hyperparameters - if there are missing keys in the config file,
    we will retrieve the default values using the key on the DEFAULT_CONFIG dictionary.
    Args:
        None
    Returns:
        python dictionary containing the training configuration
    """
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r") as f:
            config = json.load(f)
            # fill in missing keeys with default values
            for key, value in DEFAULT_CONFIG.items():
                if key not in config:
                    config[key] = value
                    print(
                        f"[trainer] Missing key: {key} encountered in CONFIG_PATH - using default value from DEFAULT_CONFIG: {value} "
                    )
            return config

        # if CONFIG_PATH does not exist, return a copy of the DEFAULT_CONFIG
        return DEFAULT_CONFIG.copy()


def _get_sample_weights(y: pd.Series, config: dict) -> np.ndarray:
    """
    Returns per-sample training weights.
    'uniform'  — all equal (default)
    'recency'  — exponential decay favouring recent samples
    'class_balance' — weight by target quantile (rare values get higher weight)
    """
    mode = config.get("sample_weights", "uniform")
    n = len(y)

    if mode == "recency":
        lam = config.get(
            "recency_weight", 0.01
        )  # the bigger lam is, the more recent samples are weighted more heavily (steeper diff between recent and older samples)
        weights = np.exp(lam * np.arange(n))
        return weights / weights.sum() * n  # normalise weights to sum to n

    if mode == "class_balance":
        quantiles = pd.qcut(y, q=10, labels=False, duplicates="drop")
        counts = quantiles.value_counts()
        weights = quantiles.map(lambda q: 1.0 / counts.get(q, 1))
        return (weights / weights.sum() * n).to_numpy()

    return np.ones(n)  # uniform weights


def _build_model(config: dict) -> Pipeline:
    if config.get("model_type") == "xgboost":
        try:
            from xgboost import XGBRegressor

            reg = XGBRegressor(
                n_estimators=config.get("n_estimators", 200),
                max_depth=config.get("max_depth", 6),
                learning_rate=0.05,
                random_state=42,
                n_jobs=-1,
                verbosity=0,
            )
        except ImportError:
            print("[trainer] XGBoost not installed, falling back to RandomForest")
            return _build_rf_estimator(config)
    else:
        reg = _build_rf_estimator(config)
    return Pipeline([("scaler", StandardScaler()), ("model", reg)])


def _build_rf_estimator(config: dict):
    return RandomForestRegressor(
        n_estimators=config.get("n_estimators", 200),
        max_depth=config.get("max_depth", None),
        min_samples_leaf=config.get("min_samples_leaf", 5),
        random_state=42,
        n_jobs=-1,
    )


def train(
    train_df: pd.DataFrame,
    strategy_name: str = "baseline",
    config: Optional[dict] = None,
) -> Pipeline:
    """
    Trains the model on the provided DataFrame using the given config.
    Saves the trained model to disk and returns the fitted pipeline.

    Args:
        train_df: concatenated features from retrieved demand and weather features (with engineered features)
        strategy_name: This is just a name to keep track of our training objective because agents would subsequently use
        this function to train, base on their reasoning and analyses

    Returns:
        trained sklearn Pipeline object containing preprocessing steps as well

    TODO:
    1. load configuration
    2. select only relevant features, drop irrelevant
    3. Fit - sklearn pipeline and pass sample_weight through the final estimator
    4. save the pipeline to the using joblib
    5. return the pipeline
    """
    # if no config is provided, load the config from CONFIG_PATH
    if config is None:
        config = load_config()

    feature_cols = [
        col
        for col in get_feature_columns()
        if col not in config.get("features_to_drop", [])
    ]
    X = train_df[feature_cols]
    y = train_df[TARGET_COLUMN]

    # Apply data window (take last N days if specified)
    # Because our data is on an hourly basis, we multiply by 24 to get the number of hours in the window which would correspond the
    # correct number of rows to keep in the training data

    window_days = config.get("data_window_days")
    if window_days is not None and len(train_df) > window_days * 24:
        cutoff = len(train_df) - window_days * 24
        X = X.iloc[cutoff:]
        y = y.iloc[cutoff:]

    sample_weights = _get_sample_weights(y, config)
    pipeline = _build_model(config)

    # Fit - sklearn pipeline pass sample_weights through to the final estimator
    pipeline.fit(X, y, model__sample_weight=sample_weights)

    # save pipeline using joblib
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"[trainer] Trained {strategy_name} on {len(X)} samples")
    return pipeline


def load() -> Pipeline:
    """
    this model is not the estimator per se but the entire pipeline object that also contains preprocessing
    such as StandardScaler() etc
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"No model at {MODEL_PATH}. Run train() first.")
    return joblib.load(MODEL_PATH)


# Evaluate and Log
@dataclass
class EvalResult:
    mae: float
    rmse: float
    r2: float
    mape: float
    n_samples: int
    strategy: str = "baseline"

    def to_dict(self) -> dict:
        return {
            "mae": self.mae,
            "rmse": self.rmse,
            "r2": self.r2,
            "mape": self.mape,
            "n_samples": self.n_samples,
            "strategy": self.strategy,
        }


def evaluate(
    pipeline: Pipeline, df: pd.DataFrame, config: Optional[dict] = None
) -> EvalResult:  # noqa: UP045
    """
    Evaluate on the holdout set by using model's predict method on it
    Use MAE, RMSE, r2, and MAPE as evaluation metric

    Args:
        pipeline: the trained pipeline object that was fitted on the train_df (it should not have any interaction with hold_out_df at all)
        df      : the dataframe to be used for training
        config  : this is a dictionary containing the hyperparameters of the model we are using

    TODO:
    0. if config is None, load config from CONFIG_PATH which is a json file
    0. drop features that are not needed or not useful
    1. using the predict method of the pipeline object, keep the predictions in a dataframe
    2. get the score quantities from the various evaluation metric mentioned above and store it in EvalResult
    """
    if config is None:
        config = load_config()

    feature_cols = [
        c for c in get_feature_columns() if c not in config.get("feature_to_drop", [])
    ]
    X = df[feature_cols]
    y = df[TARGET_COLUMN]

    preds = pipeline.predict(X)
    mae = mean_absolute_error(y, preds)
    rmse = np.sqrt(mean_squared_error(y, preds))
    r2 = r2_score(y, preds)
    mape = (
        np.mean(np.abs((y.to_numpy() - preds) / np.maximum(np.abs(y), 1))) * 100
    ).item()

    return EvalResult(mae=mae, rmse=rmse, r2=r2, mape=mape, n_samples=len(y))


def log_performance(result: EvalResult, user_tz: str, label: str = ""):
    """
    Appends performance to the history log using HISTORY_PATH as the path object.
    TODO:
    1. create parent folder for history log json file called model
    2. if there is already a history json file, open that file as python dict and appened current timestamp(isoformat), label, EvalResult
    3. note that EvalResult instance object can be converted into a dictionary using `.to_dict()` method
    4. Then open HISTORY_PATH again in write mode (which wipes the file clean) then dump the updated history log
    """
    HISTORY_PATH.parent.mkdir(exist_ok=True)
    history = []
    if HISTORY_PATH.exists():
        with open(HISTORY_PATH) as f:
            history = json.load(f)

    from datetime import datetime

    history.append(
        {
            "timestamp": datetime.now(tz=ZoneInfo(user_tz)).isoformat(),
            "label": label,
            **result.to_dict(),
        }
    )


# Save baseline info
baseline_mae = result.mae

baseline_info = {
    "baseline_mae": baseline_mae,
    "established at": datetime.now(tz=ZoneInfo(user_tz)).isoformat(),
    "holdout_period": {
        "start": str(holdout_df["timestamp"].min()),
        "end": str(holdout_df["timestamp"].max()),
        "n_rows": len(holdout_df),
    },
    "training_period": {
        "start": str(train_df["timestamp"].min()),
        "end": str(train_df["timestamp"].max()),
        "n_rows": len(train_df),
    },
    "version": 1,
}
with open(BASELINE_INFO_PATH, "w") as f:
    json.dump(baseline_info, f, indent=2)

print(f"\n[setup] Baseline MAE: {baseline_info['baseline_mae']}")
print(f"[setup] Holdout saved: {HOLDOUT_PATH}")
print(f"[setup] Baseline info: {BASELINE_INFO_PATH}")
print(
    "\n[setup] Done. Run: python main.py simulate --drift covariate OR label OR concept OR data quality"
)
