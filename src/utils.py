import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
import requests


class NumpyEncoder(json.JSONEncoder):
    """
    Custom JSON encoder that handles numpy types.
    Python's json module only knows about BASIC PYTHON TYPES!
    numpy has its own bool, int and flot types that look like Python types
    but are technically different classes.
    This encoder converts them to plain Python types before serialisation
    """

    def default(self, obj):
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        # this returns json.JSONEncoder default encoding behavior, if it meets
        # some other type that default jsonENCODER doesn't handle, and this extended default
        # method doesn't handle as well (meaning all the numpy types above), then it displays
        # JSONEncoder error msg without having us to write a new error handling msg
        return super().default(obj)


def call_llm(system: str, user: str, max_tokens: int = 600) -> str:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError("ANTHROPIC_API_KEY not set.")
    resp = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json={
            "model": "claude-sonnet-4-6",
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["content"][0]["text"]


def pd_datetime(dt: datetime) -> pd.Timestamp:
    """
    convert a datetime object to pandas timestamp without timezone info
    """
    return pd.Timestamp(dt).tz_localize(None)


def holidays_between_dates(start_date, end_date, country="NL"):
    """
    Returns a list of holidays between two dates for a given country.
    """
    import holidays

    years_needed = range(start_date.year, end_date.year + 1)
    holidays_obj = holidays.country_holidays(country, years=years_needed)
    holidays_set = {date.strftime("%Y-%m-%d") for date in holidays_obj}

    return holidays_set
