"""
feature_engineer.py
Merge ENTSOE-E demand + Open-Meteo weather and also engineer potentially useful features.

Features created:
- Time features: hour, day_of_week, is_weekend, is_holiday
- Lag Features: demand_lag_1h, lag_24h, lag_168h (1 week)
- Rolling Features: rolling_mean_24h, rolling_std_24h, rolling_mean_7d
- Weatber: temperature_c, wind_speed_kmh, cloud_cover_pct
- Interaction: temp_x_hour (temperature x hour captures demand-temp interaction)
"""

from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd


def build_features(
    demand_df: pd.DataFrame, weather_df: pd.DataFrame, holidays: Optional[set] = None
) -> pd.DataFrame:
    """
    Merge demand and weather, engineer features. Ouput DataFrame is ready for sklearn input.

    Args:
        demand_df: columns [timestamp, demand_mw]
        weather_df: columns [timestamp, temperature_c, wind_speed_kmh, cloud_cover_pct, precipitation_mm]
        holidays: set of date strings "YYYY-MM-DD" for NL public holidays

        Returns:
            DataFrame with all features + target column 'demand_mw'
    """

    # Merge on timestamp
    df = pd.merge(demand_df, weather_df, on="timestamp", how="inner")
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Time features
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["month"] = df["timestamp"].dt.month
    df["day_of_year"] = df["timestamp"].dt.dayofyear
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    if holidays:
        df["is_holiday"] = (
            df["timestamp"].dt.strftime("%Y-%m-%d").isin(holidays).astype(int)
        )
    else:
        df["holidays"] = 0

    # Cyclical encoding for hour and month (preserve periodicity)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    # Lag features
    df["demand_lag_1h"] = df["demand_mw"].shift(1)
    df["demand_lag_24h"] = df["demand_mw"].shift(24)
    df["demand_lag_168h"] = df["demand_mw"].shift(168)  # 1 week

    # Rolling features
    df["rolling_mean_24h"] = df["demand_mw"].shift(1).rolling(24).mean()
    df["rolling_std_24h"] = df["demand_mw"].shift(1).rolling(24).std()
    df["rolling_mean_7d"] = df["demand_mw"].shift(1).rolling(168).mean()  # 1 week

    # Interaction features
    df["temp_x_hour"] = df["temperature_c"] * df["hour"]
    df["temp_squared"] = df["temperature_c"] ** 2

    # Drop rows with NaN values (due to lag/rolling)
    df = df.dropna().reset_index(drop=True)

    return df


def get_feature_columns() -> list:
    """
    Returns the canonical ordered list of feature names.
    """
    return [
        "hour",
        "day_of_week",
        "month",
        "day_of_year",
        "is_weekend",
        "is_holiday",
        "hour_sin",
        "hour_cos",
        "month_sin",
        "month_cos",
        "demand_lag_1h",
        "demand_lag_24h",
        "demand_lag_168h",
        "rolling_mean_24h",
        "rolling_std_24h",
        "rolling_mean_7d",
        "temperature_c",
        "wind_speed_kmh",
        "cloud_cover_pct",
        "precipitation_mm",
        "temp_x_hour",
        "temp_squared",
    ]


TARGET_COLUMN = "demand_mw"


# Inject drift into current data
def inject_drift(
    current_base: pd.DataFrame, drift_type: str, magnitude: float = 1.0
) -> pd.DataFrame:
    """
    Inject drift into current_df based on the given drift type.

    Args:
        current_base: dataframe that is the most recent n_window_days (by default 14 days) in which we have the demand data, we just want to check
                    whether the current model is still capable of predicting future data well. note that the baseline model has not seen the current_data
        drift_type: user specify the drift type he/she wants to simulate

    Returns:
        Modified current dataframe injected with drift

    TODO:
        1. for each of the drift type we need to adjust accordingly:
            a. covariate drift: heatwave - shift temperature distribution upwards with corresponding change in demand (change in P(X) distribution)
            b. concept drift: heatpump adoption spikes - demand rises MORE steeply with change in temp (change in P(Y|X)
            c. label drift: industrial shutdown (due to strikes?) - demand drops without any change in X, (P(Y) changed)
            d. data_quality drift: temperature sensor malfunctions
        2. return a copy of that dataframe injected with drift
    """

    current_base = current_base.copy()

    if drift_type == "covariate_drift":
        # Shift temperature distribution upward (heatwave)
        #  heatwave - shift temperature distribution upwards with corresponding change in demand (change in P(X) distribution)
        # this change in distirbution is not previously seen in training data, assuming the model is not able to extrapolate to this new distribution,
        # we expect the model to perform poorly on this new data.
        temp_shift = magnitude * 8.0
        current_base["temperature_c"] += temp_shift

        # Adjust demand to reflect the real causal relationship
        # In NL electricity data, each 1 deg above 18 deg adds
        # roughly 150 - 200 MW of cooling demand (air conditioning load)
        # Below ~ 15 deg, each 1 deg drop adds roughly 200 - 250 MW of heating demand (heating load)
        # We use a simplified linear approximation here
        cooling_threshold = (
            18.0  # above this temp, the cooling demand starts to increase
        )
        extra_cooling_demand = (
            np.maximum(current_base["temperature_c"] - cooling_threshold, 0) * 180
        )
        original_cooling_demand = (
            np.maximum(
                (current_base["temperature_c"] - temp_shift) - cooling_threshold, 0
            )
            * 180
        )
        # Add the INCREMENTAL demand from the temperature shift
        current_base["demand_mw"] += extra_cooling_demand - original_cooling_demand

        # Recalculate interaction features to stay consistent
        current_base["temp_x_hour"] = (
            current_base["temperature_c"] * current_base["hour"]
        )
        current_base["temp_squared"] = current_base["temperature_c"] ** 2

        # Recalculate lag and rolling features to stay consistent with new demand
        current_base["demand_lag_1h"] = current_base["demand_mw"].shift(1)
        current_base["demand_lag_24h"] = current_base["demand_mw"].shift(24)
        current_base["demand_lag_168h"] = current_base["demand_mw"].shift(168)
        current_base["rolling_mean_24h"] = (
            current_base["demand_mw"].shift(1).rolling(24).mean()
        )
        current_base["rolling_std_24h"] = (
            current_base["demand_mw"].shift(1).rolling(24).std()
        )
        current_base["rolling_mean_7d"] = (
            current_base["demand_mw"].shift(1).rolling(168).mean()
        )

        # Fill NaNs introduced by lag recalculation
        current_base = current_base.dropna().reset_index(drop=True)

        print(
            f"[drift] Injected covariate drift: temperature +{temp_shift:.1f}°C, "
            f"demand adjusted by ~{(extra_cooling_demand - original_cooling_demand).mean():.0f} MW avg"
        )

    elif drift_type == "concept":
        # heatpump adoption spikes - demand rises MORE steeply with change in temp (change in P(Y|X))
        # the r/s between temperature and demand is now differently than seen during training, expect poor
        # model performance
        extra_demand = (
            magnitude * 200 * np.maximum(current_base["temperature_c"] - 15, 0)
        )
        current_base["demand_mw"] += extra_demand

        current_base["demand_lag_1h"] = current_base["demand_mw"].shift(1)
        current_base["demand_lag_24h"] = current_base["demand_mw"].shift(24)
        current_base["demand_lag_168h"] = current_base["demand_mw"].shift(168)
        current_base["rolling_mean_24h"] = (
            current_base["demand_mw"].shift(1).rolling(24).mean()
        )
        current_base["rolling_std_24h"] = (
            current_base["demand_mw"].shift(1).rolling(24).std()
        )
        current_base["rolling_mean_7d"] = (
            current_base["demand_mw"].shift(1).rolling(168).mean()
        )

        # Drop NaNs introduced by lag calculation
        current_base = current_base.dropna().reset_index(drop=True)

        print(
            "[drift] Injected concept drift: demand rises more sharply with temperature."
        )

    elif drift_type == "label":
        #  label drift: industrial shutdown (due to strikes?) - demand drops without any change in X, (P(Y) changed)
        current_base["demand_mw"] *= 1 - magnitude * 0.10
        current_base["demand_lag_1h"] *= 1 - magnitude * 0.10
        current_base["demand_lag_24h"] *= 1 - magnitude * 0.10
        current_base["demand_lag_168h"] *= 1 - magnitude * 0.10
        current_base["rolling_mean_24h"] *= 1 - magnitude * 0.10
        print("[drift] Injected label drift: demand -10%")

    elif drift_type == "data_quality":
        # Temperature sensor malfunctions - introduce extreme values
        n = len(current_base)
        rng = np.random.RandomState(42)
        bad_idx = rng.choice(n, size=int(n * 0.15), replace=False)
        current_base.loc[bad_idx, "temperature_c"] = rng.uniform(80, 120, len(bad_idx))
        current_base["temp_x_hour"] = (
            current_base["temperature_c"] * current_base["hour"]
        )
        current_base["temp_squared"] = current_base["temperature_c"] ** 2
        print(
            f"[drift] Injected data quality drift: {len(bad_idx)} corrupted temperature readings"
        )

    return current_base
