"""
entsoe_fetcher.py
fetches hourly electricity demand for the Netherlands from ENTOSE-E
Falls back to realistic synthetic data if no API key is set so taht the project
can run out of the box without credentials

Note that ENTSOE API key is freely available to anyone - only a simple sign up is required
"""

import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from utils import pd_datetime

ENERGY_CACHE_PATH = Path("data/cache/entsoe_cache.parquet")


def fetch_demand(
    start: datetime, end: datetime, country_code: str = "NL", use_cache: bool = True
) -> pd.DataFrame:
    """
    Returns hourly electricity demand (MW) for the given date range with the columns:
    1. timestamp
    2. demand_mw

    Args:
        start: the earliest date to fetch demand
        end: the most recent date to fetch demand
        country_code: the country we want to extract the demand from
        use_cache: if True, it uses existing demand that was previously fetched and stored as a parquet file

    Returns:
        DataFrame containing the hourly demand data (in MW) and the corresponding timestamp starting from `start` and ends at `end`.
    """
    start = pd_datetime(start)
    end = pd_datetime(end)
    if use_cache and ENERGY_CACHE_PATH.exists():
        df = pd.read_parquet(ENERGY_CACHE_PATH)
        mask = (df["timestamp"] >= start) & (df["timestamp"] <= end)
        if mask.sum() > 0:
            cached_end = df[mask]["timestamp"].max()
            coverage_gap = (end - cached_end).total_seconds() / 3600

            if coverage_gap <= 2:
                # if the end datetime is wiithin 2 hours difference with the cached dataframe latest data
                # we will just load the cached data, we don't want to re-fetch because there is usually a small 1-2 hours
                # delay
                print(
                    f"[entsoe] Loaded {mask.sum()} rows from cache with latest timestamp: {cached_end} "
                    f"because the latest datetime in cache is only {coverage_gap:.1f} hrs from current time (>2hrs then fetch)"
                )
                return df[mask].reset_index(drop=True)
            else:
                # Cache is stale - missing recent data
                print(
                    f"[entsoe] Cache is outdated - missing "
                    f"{coverage_gap:.1f} hrs of data up to {end.strftime('%Y-%m-%d %H:%M')}. "
                    f"Fetching fresh data..."
                )

    # fetch fresh data from entsoe
    api_key = os.environ.get("ENTSOE_API_KEY")
    if api_key:
        return _fetch_real(start, end, country_code, api_key)
    else:
        print(
            f"[entsoe] No ENTSOE_API_KEY found - using synthetic {country_code} demand data"
        )
        return _generate_synthetic(start, end)


def _fetch_real(
    start: datetime, end: datetime, country_code: str, data_tz: str, api_key: str
) -> pd.DataFrame:
    """
    To fetch data from entsoe using EntsoePandasClient

    Args:
        start: the earliest date to fetch demand
        end: the most recent date to fetch demand
        country_code: the country we want to extract the demand from
        api_key: entsoe api key needed - login to entsoe to get the key

    Return:
        DataFrame containing the latest demand data along with its corresponding hourly timestamp

    NOTE: note that query_load method contains the dictionary variable called param and it contains the documentType: A65 and processType: A16 codes which points
    # to 'System total load' and 'Realised' respectively. These codes are used to fetch the actual electricity demand data from the ENTSO-E API.
    # refer to this : https://github.com/EnergieID/entsoe-py/blob/master/entsoe/entsoe.py
    # and this: https://github.com/EnergieID/entsoe-py/blob/master/entsoe/mappings.py
    """
    try:
        from entsoe.entsoe import EntsoePandasClient

        client = EntsoePandasClient(api_key=api_key)
        start_ts = pd.Timestamp(start, tz=data_tz)
        end_ts = pd.Timestamp(end, tz=data_tz)

        series = client.query_load(country_code, start=start_ts, end=end_ts)
        df = series.reset_index("timestamp", "demand_mw")
        df["timestamp"] = df["timestamp"].dt.tz_localize(
            None
        )  # remove timezone info, easier to work with the data when merging
        _cache(df)
        return df
    except Exception as e:
        print(f"[entsoe] Real API failed ({e}) falling back to synthetic")
        return _generate_synthetic(start, end)


def _generate_synthetic(start: datetime, end: datetime) -> pd.DataFrame:
    """
    Generates realistic NL electricity demand with:
    - Daily seasonality (morning and evening peaks)
    - Weekly seasonality (lower weekends)
    - Annual seasonality (higher winter/summer)
    - Temperature correlation (added later by feature engineer)
    - Gaussian noise

    Args:
        start: earliest date to create synthetic weather data
        end: latest date to create synthetic weather data

    Returns:
        Dataframe of synthetic data with columns: "timestamp", "demand_dw"

    """
    hours = pd.date_range(start=start, end=end, freq="h").tz_localize(None)
    n = len(hours)

    hour_of_day = hours.hour
    day_of_week = hours.dayofweek
    day_of_year = hours.dayofyear

    # base demand ~14,000 MW
    base = 14000

    # Daily profile: two peaks - morning (8-9am) and evening (6-8pm)
    daily = (
        2000 * np.exp(-0.5 * ((hour_of_day - 8.5) / 1.8) ** 2)
        + 1800 * np.exp(-0.5 * ((hour_of_day - 19.0) / 2.0) ** 2)
        - 800 * np.exp(-0.5 * ((hour_of_day - 3.0) / 2.0) ** 2)
    )

    # Weekly effect: weekends  ~ 15% lower
    weekly = np.where(day_of_week >= 5, -2000, 0)

    # Annual seasonality: higher in winter and mid-summer
    # period of 365 days with a phase shift of 15 days - which is Jan 15 & amplitude of 1500
    annual = 1500 * np.cos(2 * np.pi * (day_of_year - 15) / 365)

    # Trend: slight upward drift over years
    trend = np.linspace(0, 200, n)

    # Noise
    noise = np.random.RandomState(42).normal(0, 300, n)

    demand = base + daily + weekly + annual + trend + noise
    demand = np.maximum(demand, 5000)  # floor is 5000

    df = pd.DataFrame({"timestamp": hours, "demand_mw": demand.round(1)})
    _cache(df)
    return df


def _cache(df: pd.DataFrame):
    """
    seems like this is to check existing cache and if it exist then it will append the new
    data to the existing cache and drop duplicated data (check timestamps) and save it
    back to the cache file
    """
    ENERGY_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if ENERGY_CACHE_PATH.exists():
        existing = pd.read_parquet(ENERGY_CACHE_PATH)
        df = (
            pd.concat([existing, df])
            .drop_duplicates("timestamp")
            .sort_values("timestamp")
        )
    df.to_parquet(ENERGY_CACHE_PATH, index=False)
    print(f"[entsoe] Cached {len(df)} rows to {ENERGY_CACHE_PATH}")
