"""
main.py
This is the main module to generate drift reports, detect drift, and visualise drift in data. And LLM agent can train models with diff configs to fit the model.

Commands:
python main.py setup - generate baseline data and train initial ML model
python main.py simulate --drift covariate - inject covariate drift and run full agent loop
"""

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from sklearn.model_selection import train_test_split

from utils import holidays_between_dates, pd_datetime

HOLDOUT_PATH = Path("model/holdout_df.parquet")
PERMANENT_MODEL_PATH = Path("model/saved_model.pkl")
BASELINE_INFO_PATH = Path("model/baseline_info.json")


def setup(
    n_days_history: int = 365,
    current_window_days: int = 14,
    user_tz: str = "Asia/Singapore",
    data_tz: str = "Europe/Amsterdam",
):
    """
    Generate baseline data and train initial ML model
    1. Fetch N days of historical data
    2. Train baseline model
    3. Save performance to history

    Note: we split into reference and current data first before train_test_split because user would usually
    supply the `setup` command followed by the `simulate` command immediately. In simulation, we split the full data into
    reference and current and then inject the current data with drift. The current data window is 14 days because
    firstly, it is small enough capture recent drift as it occurs and big enough to be statistically significant (14 x 24 rows of data)

    In real case scenarios, the baseline model is trained on the full data with a holdout set which remains permanently fixed (until retraining occurs)
    for evaluation. As time passes, new data streams in and we monitor any changes that occur by evaluating the model's performance
    on the current_data, which is the latest 14 days available, against the baseline MAE that is evaluated on the holdout set.

    Since drift monitoring occurs everyday, then the 14 days window current data will overlap with the holdout data for a period of time
    until drift monitoring occurs for more than 14 days.

    In our case, for demonstration purposes, we would use commands `setup` and `simulate` consecutively. This means that, if we do
    not intervene, the current_data window would be nearly the same as the holdout_set. This is not representative of how reality for the reasons below:

    1. In reality, drift usually occurs after the baseline model training, because any drift that occurs during our initial baseline training should have been
    captured by the training itself. Of course there is a possibility drift occuring only in the holdout set or drift that occurs recently and is continuing beyond
    our holdout set and into the future current data set. We assume that that is not the case here. For fututre work, we could compare the statistics between the training set and the
    holdout set to ensure that no drift occurs? If it does occur the stats don't match what do we do? maybe we should manually increase the recency weighting to the most recent one?
    So if we were to inject drift into the current_data immediately after training the baseline ML, that would be a highly specific case as mentioned just before this.
    For the most part, drift occurs some time after we have the baseline model, so we should not have the drift injected onto the same date range as the holdout set.

    2. Now, even though the baseline model has been trained on the holdout set, we have evaluated it on the holdout set for our baseline MAE and information has been gained
    it would be unwise to alter data that which the model has already somewhat seen it where information has been extracted.

    For the above two reasons, we decided to introduce the reference and current data right from the setup() function and current_data would have no date overlap with the
    holdout set. and the current data becomes the so-to-speak future data that streams in.
    """

    from data.entsoe_fetcher import fetch_demand
    from data.feature_engineer import build_features
    from data.weather_fetcher import fetch_weather
    from model.trainer import (
        DEFAULT_CONFIG,
        evaluate,
        log_performance,
        save_config,
        train,
    )

    end = datetime.now(tz=ZoneInfo(user_tz)).replace(minute=0, second=0, microsecond=0)
    end = end.astimezone(ZoneInfo(data_tz))
    start = end - timedelta(days=n_days_history)

    print(f"timezone: {data_tz}, start time: {start}, end time: {end}")

    demand_df = fetch_demand(start, end)
    weather_df = fetch_weather(start, end)

    # get the set of holidays between start and end dates
    holidays = holidays_between_dates(start, end, country="NL")
    df = build_features(demand_df, weather_df, holidays=holidays)
    print(f"[setup] Feature dataset: {len(df)} rows, {df.shape[1]} columns")

    # split with reference and current first then train/holdout split
    wdw_start = end - timedelta(days=current_window_days)
    wdw_start = pd.to_datetime(wdw_start).tz_localize(None)
    ref_df = df[df["timestamp"] < wdw_start].reset_index(drop=True)
    train_df, holdout_df = train_test_split(ref_df, test_size=0.1, shuffle=False)
    print(
        f"[setup] Training data:  {len(train_df)} rows "
        f"({train_df['timestamp'].min().date()} → "
        f"{train_df['timestamp'].max().date()})"
    )

    print(
        f"[setup] Holdout data:   {len(holdout_df)} rows "
        f"({holdout_df['timestamp'].min().date()} → "
        f"{holdout_df['timestamp'].max().date()})"
    )

    # start of trainer.py
    # Save default config and train

    # the initial training config will be the default config
    save_config(config=DEFAULT_CONFIG)
    pipeline = train(train_df, strategy_name="baseline")

    # Evaluate and Log
    result = evaluate(pipeline, holdout_df)
    log_performance(result, label="baseline_initial", user_tz=user_tz)
    holdout_df.to_parquet(HOLDOUT_PATH, index=False)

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


def simulate(
    drift_type: str = "covariate",
    n_days_history: int = 365,
    current_window_days: int = 14,
    user_tz: str = "Asia/Singapore",
    data_tz: str = "Europe/Amsterdam",
):
    """
    Inject drift into the data and run full agent loop
    1. Build reference data (last N days)
    2. Generate a drifted current batch
    3. Detects drift
    4. Runs the full agent loop

    Note that in our ML training, deployment and monitoring, we split our data into reference
    which is used for training, and current which is the current window we want to use the ML to predict. We have the
    demand data for current window, what we want to know is the performance of the model on data it hasn't seen and whether
    drift in data has occured - beyond what it has seen during training. Reference is further split into
    train_df and holdout_df which is used to train and evaluate our model. The assumption here is that our holdout
    set is representative of our current_data. In terms of datetime, holdout and current should be adjacent with current
    being the most recent data.

    """
    from agent.loop import run_overnight_loop
    from data.entsoe_fetcher import ENERGY_CACHE_PATH, fetch_demand
    from data.feature_engineer import build_features, inject_drift
    from data.weather_fetcher import WEATHER_CACHE_PATH, fetch_weather

    # Verify baseline model, data exist first, if not run setup()
    if not PERMANENT_MODEL_PATH.exists():
        raise FileNotFoundError(
            "No model found. Run setup first:\n python main.py setup"
        )
    if not HOLDOUT_PATH.exists() or not BASELINE_INFO_PATH.exists():
        raise FileNotFoundError(
            "Holdout or baseline info missing. Re-run setp:]\npython main.py setup"
        )
    if not ENERGY_CACHE_PATH.exists():
        raise FileNotFoundError(
            f"No energy cache found in {ENERGY_CACHE_PATH}. Re-run setup:\npython3 main.py setup"
        )
    if not WEATHER_CACHE_PATH.exists():
        raise FileNotFoundError(
            f"No weather cache found in {WEATHER_CACHE_PATH}. Re-run setup:\npython3 main.py setup"
        )

    # Load saved baseline
    holdout_df = pd.read_parquet(HOLDOUT_PATH)
    with open(BASELINE_INFO_PATH) as f:
        baseline_info = json.load(f)
    baseline_mae = baseline_info["baseline_mae"]

    print(f"\n[simulation] Loaded baseline MAE: {baseline_mae:.1f} MW")
    print(
        f"[simulation] Holdout period: "
        f"{baseline_info['holdout_period']['start'][:10]} → "
        f"{baseline_info['holdout_period']['end'][:10]}"
    )

    print(f"\n[simulate] Simulating '{drift_type}' drift event")

    # Datetime objects for reference_data start, current_data_start and end
    end = datetime.now(tz=ZoneInfo(user_tz)).replace(minute=0, second=0, microsecond=0)
    end = end.astimezone(tz=ZoneInfo(data_tz))
    ref_start = (end - timedelta(days=n_days_history)).replace(
        minute=0, second=0, microsecond=0
    )
    cur_start = (end - timedelta(days=current_window_days)).replace(
        minute=0, second=0, microsecond=0
    )
    # Build reference data (last N days)
    demand_df = fetch_demand(ref_start, end)
    weather_df = fetch_weather(ref_start, end)
    holidays = holidays_between_dates(ref_start, end, country="NL")
    full_df = build_features(demand_df, weather_df, holidays=holidays)

    # Split into reference and current batches
    reference_df = full_df[full_df["timestamp"] < pd_datetime(cur_start)].reset_index(
        drop=True
    )
    current_base = full_df[full_df["timestamp"] >= pd_datetime(cur_start)].reset_index(
        drop=True
    )

    # Inject drift into current data
    current_df = inject_drift(current_base, drift_type=drift_type)

    # Holdout from reference (last 10%)
    _, holdout_df = train_test_split(
        reference_df, test_size=0.1, train_size=0.9, shuffle=False
    )

    # Run the full overnight agent loop
    run_log = run_overnight_loop(
        reference_df=reference_df,
        current_df=current_df,
        holdout_df=holdout_df,
        user_tz=user_tz,
        holidays=holidays,
    )

    print(f"\n [simulation] Don. Status: {run_log.get('status')}")
    print("[simulation] Open the dashboard: streamlit run app.py")
    return run_log


def monitor(
    n_days_history: int = 365,
    current_window_days: int = 14,
    user_tz: str = "Asia/Singapore",
    data_tz: str = "Europe/Amsterdam",
):
    """
    Run drift detection only without the agent loop - just for monitoring.
    Args:
        None
    Returns:
        A DriftReport object

    1. Builds reference data (last N days)
    2. Generate a current batch
    3. Detects drift
    4. save report
    """
    from data.entsoe_fetcher import fetch_demand
    from data.feature_engineer import TARGET_COLUMN, build_features, get_feature_columns
    from data.weather_fetcher import fetch_weather
    from monitoring.drift_detector import detect_drift

    # Datetime objects for reference_data start, current_data_start and end
    end = datetime.now(tz=ZoneInfo(user_tz)).replace(minute=0, second=0, microsecond=0)
    end = end.astimezone(tz=ZoneInfo(data_tz))
    ref_start = (end - timedelta(days=n_days_history)).replace(
        minute=0, second=0, microsecond=0
    )
    cur_start = (end - timedelta(days=current_window_days)).replace(
        minute=0, second=0, microsecond=0
    )
    # Build reference data (last N days)
    demand_df = fetch_demand(ref_start, end)
    weather_df = fetch_weather(ref_start, end)

    holidays = holidays_between_dates(ref_start, end, country="NL")
    full_df = build_features(demand_df, weather_df, holidays=holidays)

    # Split into reference and current batches
    reference_df = full_df[full_df["timestamp"] < pd_datetime(cur_start)].reset_index(
        drop=True
    )
    current_base = full_df[full_df["timestamp"] >= pd_datetime(cur_start)].reset_index(
        drop=True
    )

    feature_cols = [c for c in get_feature_columns() if c in full_df.columns]
    report = detect_drift(
        reference=reference_df[feature_cols],
        current=current_base[feature_cols],
        feature_cols=feature_cols,
        ref_target=reference_df[TARGET_COLUMN],
        cur_target=current_base[TARGET_COLUMN],
        holidays=holidays,
    )

    # save and return report
    report.save()
    print(f"\n [monitor] {report.to_agent_prompt()}")
    return report


# --CLI--------------------------------------------------------------
if __name__ == "__main__":
    # initialise argparse instance for CLI
    parser = argparse.ArgumentParser(description="Energy Drift Agent")
    # add a menu container using add_subparsers()
    # captured by args.command, subsequent menu item is captured by this args.command
    # if multiple arguments needed, args.command will store a list of those arguments
    sub = parser.add_subparsers(dest="command")
    # add menu items using add_parser()
    # note that drift become the variable we store the value when the user provies the input
    # because the default action argument is "store", we can access the value of drift by args.drift

    # add setup menu item
    sub.add_parser("setup", help="Generate data and train baseline model")

    # add simulate menu item
    sim = sub.add_parser("simulate", help="Run a drift simulation")
    sim.add_argument(
        "--drift",
        choices=["covariate", "concept", "label", "data_quality"],
        default="covariate",
    )

    # add monitor menu item
    sub.add_parser("monitor", help="Run drift detection only")

    # menu items should have been added BEFORE THIS LINE
    args = parser.parse_args()  # this  parse command line arguments provided by user in temrinal and store them in args

    if args.command == "setup":
        setup()

    elif args.command == "simulate":
        model_path = Path("model/saved_model.pkl")
        if not model_path.exists():
            print("[simulation] No model found - training baseline first")
            print("run setup() function")
        elif model_path.exists():
            simulate(drift_type=args.drift)
            print(f"run simulate() function with drift type: {args.drift}")

    elif args.command == "monitor":
        monitor()
        print("run monitor() function")

    else:
        parser.print_help()
