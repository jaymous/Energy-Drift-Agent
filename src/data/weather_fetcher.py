"""
weather_fetcher.py
Fetches hourly weatehr data for De Bilt, Netherlands from Open-Meteo
Completely free - no API key required

Variables fetched:
- temperature_2m (degree) - stronger predictor of energy demand
- wind_speed_10m (km/h) - affects wind generation and heating demand
- cloud_cover (%) - affects solar generation
- preciptation (mm) - minor demand affect
"""

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from utils import pd_datetime

WEATHER_CACHE_PATH = Path("data/cache/weather_cache.parquet")

# De Bilt - Netherlandsa reference weather station
NL_LAT = 52.1
NL_LON = 5.18


def fetch_weather(
    start: datetime,
    end: datetime,
    lat: float = NL_LAT,
    lon: float = NL_LON,
    use_cache: bool = True,
) -> pd.DataFrame:
    """
    Returns hourly weather data for the given date range.
    Columns: timestamp, temperature_c, wind_speed_kmh, cloud_cover_pct, precipitation_mm
    """
    start = pd_datetime(start)
    end = pd_datetime(end)
    if use_cache and WEATHER_CACHE_PATH.exists():
        # if cached data is within 2h of `end` datetime, just load cacheed data
        df = pd.read_parquet(WEATHER_CACHE_PATH)
        mask = (df["timestamp"] >= start) & (df["timestamp"] <= end)
        if mask.sum() > 0:
            cached_end = df[mask]["timestamp"].max()
            coverage_gap = (end - cached_end).total_seconds() / 3600
            if coverage_gap <= 2:
                print(f"[weather] Loaded {mask.sum()} rows from cache")
                return df[mask].reset_index(drop=True)
            else:
                # Cache is stale - missing recent data
                print(
                    f"[weather] Cache is stale by {coverage_gap:.0f}h - fetching fresh..."
                )

    try:
        return _fetch_real(start, end, lat, lon)
    except Exception as e:
        print(
            f"[weather] Open-Meteo API failed with error:\n {e}"
            f" - using synthetic weather"
        )
        return _generate_synthetic(start, end)


def _fetch_real(start, end, lat, lon) -> pd.DataFrame:
    """
    refer to this for Open-Meteo API docs:
    # for start_hour variable:
    https://open-meteo.com/en/docs?timeformat=unixtime&timezone=Europe%2FLondon&past_days=92&hourly=temperature_2m,cloud_cover,rain,soil_temperature_6cm&time_mode=time_interval&start_date=2026-10-06&end_date=2026-10-20#:~:text=06%2D30).-,start_hour,-end_hour%0Astart_minutely_15%0Aend_minutely_15
    """
    start_str = start.strftime("%Y-%m-%dT%H:%M")
    end_str = end.strftime("%Y-%m-%dT%H:%M")

    url = (
        f"https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={lat}&longitude={lon}"
        f"&start_hour={start_str}&end_hour={end_str}"
        f"&hourly=temperature_2m,wind_speed_10m,cloud_cover,precipitation"
        f"&timezone=Europe/Amsterdam"
    )

    print(f"[weather] Fetching from Open-Meteo {start_str} to {end_str}")
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    data = resp.json()["hourly"]

    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(data["time"]),
            "temperature_c": data["temperature_2m"],
            "wind_speed_kmh": data["wind_speed_10m"],
            "cloud_cover_pct": data["cloud_cover"],
            "precipitation_mm": data["precipitation"],
        }
    )

    df["timestamp"] = df["timestamp"].dt.tz_localize(None)
    _cache(df)
    print(f"[weather] Fetched {len(df)} rows")
    return df


def _generate_synthetic(start: datetime, end: datetime) -> pd.DataFrame:
    """
    Synthetic NL weather with realistic seasonal pattern.
    """

    hours = pd.date_range(start=start, end=end, freq="h")
    n = len(hours)
    rng = np.random.RandomState(42)
    day = hours.dayofyear
    hour = hours.hour

    # NL annual temperature: cold winter, mild summer, ~10 deg annual mean
    temp_annual = 10 + 9 * np.sin(2 * np.pi * (day - 80) / 365)
    temp_daily = 3 * np.cos(2 * np.pi * (hour - 14) / 24)
    temp_noise = rng.normal(0, 2, n)
    temperature = temp_annual + temp_daily + temp_noise

    wind_speed = np.abs(rng.normal(18, 8, n))
    cloud_cover = np.clip(rng.normal(60, 25, n), 0, 100)
    precipitation = np.maximum(rng.exponential(0.3, n) * (cloud_cover > 70), 0)

    df = pd.DataFrame(
        {
            "timestamp": hours,
            "temperature_c": temperature.round(1),
            "wind_speed_kmh": wind_speed.round(1),
            "precipitation_mm": precipitation.round(2),
        }
    )

    _cache(df)
    return df


def _cache(df: pd.DataFrame):
    WEATHER_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if WEATHER_CACHE_PATH.exists():
        existing = pd.read_parquet(WEATHER_CACHE_PATH)
        df = (
            pd.concat([existing, df])
            .drop_duplicates("timestamp")
            .sort_values("timestamp")
        )
    df.to_parquet(WEATHER_CACHE_PATH, index=False)


def get_current_weather_context(lat=NL_LAT, lon=NL_LON) -> dict:
    """
    Called by the agent's weather tool to get recent weather context.
    Returns a dict describing the last 7 days of weather anomalies.
    """
    end = datetime.now()
    start = end - timedelta(days=7)
    try:
        df = fetch_weather(start, end, lat, lon, use_cache=False)
        return {
            "period": f"{start.strftime('%Y-%m-%d %H:%M')} to {end.strftime('%Y-%m-%d %H:%M')}",
            "mean_temp_c": round(df["temperature_c"].mean(), 1),
            "max_temp_c": round(df["temperature_c"].max(), 1),
            "min_temp_c": round(df["temperature_c"].min(), 1),
            "mean_wind_kmh": round(df["wind_speed_kmh"].mean(), 1),
            "max_wind_kmh": round(df["wind_speed_kmh"].max(), 1),
            "total_precipitation_mm": round(df["precipitation_mm"].sum(), 1),
            "heatwave": df["temperature_c"].max() > 30,
            "cold_snap": df["temperature_c"].min() < -5,
            "high_wind": df["wind_speed_kmh"].max() > 60,
        }
    except Exception as e:
        return {"error": str(e), "note": "weather context unavailable"}
