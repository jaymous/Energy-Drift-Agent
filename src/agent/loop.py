"""
loop.py
Orchestrate teh full overnight agent loop.

Sequence:
 1. Diagnoser (LLM + tools)
 2. Plan      (LLM)
 3. Execute   (code - 3 retraining experiments)
 4. Reflect   (LLM - morning briefing)
 5.Save       (Briefing + MLflow + git)

 Called by the scheduler at 6pm daily, or manually via main.py.
 The Streamlit dashboard reads the saved briefing at 7 am (when imeplemented)
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

from agent.diagnoser import diagnose
from agent.executor import execute_experiments
from agent.planner import plan
from agent.reflector import reflect
from data.feature_engineer import TARGET_COLUMN, get_feature_columns
from model.trainer import evaluate, load
from monitoring.drift_detector import DriftReport, detect_drift
from utils import NumpyEncoder

BRIEFING_PATH = Path("agent/briefing")
PENDING_APPROVAL_PATH = Path("agent/pending_approval.json")


def run_overnight_loop(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    holidays: set,  # holiays is a set of dates that are holidays in the Netherlands, used for warning checks later
    user_tz: str = "Asia/Singapore",
    drift_report: Optional[DriftReport] = None,
    mlflow_logging: bool = True,
) -> dict:
    """
    Agent runs statistical analysis by using detect_drift function to determine if drift is present. If drift is present, it attemtps to diagnose
    the type of drift. It chekcs for data quality issues and escalate to human if data quality issues are found. We also stop retraining if agent has low confidence
    and if the severity is low, we escalate it to human to take a look. the agent then plans several experiments to retrain the model before executing and reflect
    on the results.

    Args:
        reference_df: the reference data that the baseline model was trained on
        current_df: is the future data that the model hasn't seen and in which drift could have occured (we inject the drift as part of our simulation)
        holdout_df: is the dataset the baseline model was evaluated on, so baseline_MAE was from this

    Returns:
        A dictionary containing the drift report, baseline mae, all the agent steps: diagnose, plan, execute, reflect and completion time


    TODO:
    1. Compute drift report, if not provided, need to code detect_drift function
    2. Diagnose drift type using drift report
    3. Hard stop for data quality issues, or if the confidence and severity is low - escalate to human, no retraining should occur
    4. Plan up to 3 experiments, conservative to aggressive
    5. Execute experiments up and obtain the EvalResult object
    6. Reflect based on diagnosis, experiment plan, experiment results, drift report, and baseline_MAE which is our initial model
    7. log run log using MLflow
    8. run_log will be dumped as a json file for briefing human and and also for requiring human approval
    9. in apply_winning_strategy function in executor.py save a separate copy of the holdout_df and its baseline_mae etc, this will serve as a reference for the user - it gets updated each time its retrained
       update baseline_info using the following format inside apply_winning_strategy
       # Update baseline info
       with open(BASELINE_INFO_PATH) as f:
            existing = json.load(f)

        updated = {
            "baseline_mae":          new_mae,
            "previous_baseline_mae": existing["baseline_mae"],
            "established_at":        datetime.now().isoformat(),
            "previous_established":  existing["established_at"],
            "holdout_period": {
                "start":  str(new_current_df["timestamp"].min()),
                "end":    str(new_current_df["timestamp"].max()),
                "n_rows": len(new_current_df)
            },
            "previous_holdout_period": existing["holdout_period"],
            "version": existing.get("version", 1) + 1
        }

        with open(BASELINE_INFO_PATH, "w") as f:
            json.dump(updated, f, indent=2)

        print(f"[approval] Model updated")
        print(f"[approval] Baseline MAE: "
            f"{existing['baseline_mae']:.1f} → {new_mae:.1f} MW")
        print(f"[approval] Holdout advanced to: "
            f"{updated['holdout_period']['start'][:10]} → "
            f"{updated['holdout_period']['end'][:10]}")
        print(f"[approval] System version: {updated['version']}")
    8. finally return the run_log dictionary
    """
    start_time = datetime.now()
    print(f"\n{'=' * 60}")
    print(f"OVERNIGHT AGENT LOOP -  {start_time.strftime('%Y-%m-%d %H:%M')}")
    print(f"{'=' * 60}")

    run_log = {
        "run_id": start_time.strftime("%Y%m%d_%H%M%S"),
        "started_at": start_time.isoformat(),
        "status": "running",
        "steps": {},
    }

    # -- Compute drift report if not provided -------------------------
    if drift_report is None:
        print("\n [loop] Computing drift report...")
        feature_cols = get_feature_columns()
        feature_cols_available = [c for c in feature_cols if c in reference_df.columns]
        datetime_features = [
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
            "timestamp",
        ]
        features_no_datetime = [
            c for c in feature_cols_available if c not in datetime_features
        ]  # no need to check drift on datetime features, they are expected to change over time (this also resolves the 0 standard deviation issue for 'is_holiday', 'month_sin', 'month_cos', 'month'))
        try:
            production_model = load()
            baseline_eval = evaluate(production_model, holdout_df)
            current_eval = evaluate(production_model, current_df)
            baseline_mae = baseline_eval.mae
            current_mae = current_eval.mae
        except Exception as e:
            baseline_mae = None
            current_mae = None
            print(
                f"[loop] Could not evaluate production model an error has occured during evaluate or load: {e}\n"
                f"[loop] setting baseline_mae and current_mae to None for now, please check for error"
            )

        drift_report = detect_drift(
            reference=reference_df[features_no_datetime],
            current=current_df[features_no_datetime],
            feature_cols=features_no_datetime,
            ref_target=reference_df[TARGET_COLUMN],
            cur_target=current_df[TARGET_COLUMN],
            baseline_mae=baseline_mae,
            current_mae=current_mae,
            holidays=holidays,
        )
        drift_report.save()

    else:
        try:
            production_model = load()
            baseline_eval = evaluate(production_model, holdout_df)
            baseline_mae = baseline_eval.mae
        except Exception as e:
            print("""Drift report for current model exist but error occured during evaluation or loading of the model with the error:
                message:""")
            raise e

    run_log["drift_report"] = drift_report.to_dict()
    run_log["baseline_mae"] = baseline_mae

    if not drift_report.dataset_drifted:
        print("\n[loop] No signficant drift detected. Loop complete.")
        run_log["status"] = "no_drift"
        run_log["completed_at"] = datetime.now().isoformat()
        _save_briefing(run_log)
        return run_log

    # -- Step 1: Diagnose ------------------
    print("\n[loop] Step 1: Diagnose")
    diagnosis = diagnose(drift_report)
    run_log["step"]["diagnosis"] = diagnosis

    # Hard stop for quality issues
    if diagnosis.get("drift_type") == "data_quality":
        print("\n[loop] Data quality issue - aborting automated retraining.")
        run_log["status"] = "escalated_data_quality"
        run_log["requires_human_approval"] = True
        run_log["escalation_reason"] = (
            "Data quality issue detected. Fix pipeline before retraining."
        )
        run_log["completed_at"] = datetime.now().isoformat()
        _save_briefing(run_log)
        _save_pending_approval(run_log)
        return run_log

    # -- Step 2: Plan ------------------
    print("\n [loop] Step 2: plan experiments")
    experiment_plan = plan(diagnosis, drift_report)
    run_log["step"]["plan"] = experiment_plan

    if experiment_plan.get("flag_human_only"):
        run_log["status"] = "escalated_human_only"
        run_log["requires_human_approval"] = True
        run_log["completed_at"] = datetime.now().isoformat()
        _save_briefing(run_log)
        _save_pending_approval(run_log)
        return run_log

    # -- Step 3: Execute ------------------
    print("\n[loop] Step 3: Exectue experiments")
    all_data_df = pd.concat([reference_df, current_df]).reset_index(drop=True)
    experiment_results = execute_experiments(experiment_plan, all_data_df, holdout_df)
    run_log["steps"]["execution"] = [
        {
            "strategy_id": r.strategy_id,
            "strategy_name": r.strategy_name,
            "config_changes": r.config_changes,
            "eval": r.eval_result.to_dict(),
        }
        for r in experiment_results
    ]

    # -- Step 4: Reflect ------------------
    print("\n[loop] Step 4: Reflect")
    reflection = reflect(
        diagnosis, experiment_plan, experiment_results, drift_report, baseline_mae
    )
    run_log["steps"]["reflection"] = reflection
    run_log["morning_briefing"] = reflection
    run_log["requires_human_approval"] = True
    run_log["status"] = "awaiting_approval"

    # -- Log to MLflow---------------------
    if mlflow_logging:
        _log_mlflow(run_log, experiment_results, reflection)
    run_log["completed_at"] = datetime.now().isoformat()
    elapsed = (datetime.now() - start_time).total_seconds()
    run_log["elapsed_seconds"] = round(elapsed, 1)

    print(f"\n{'=' * 60}")
    print(f" LOOP COMPLETE in {elapsed:.0f}s")
    print(f" Headline: {reflection.get('headline')}")
    print(" Status: awaiting human approval")
    print(f"{'=' * 60}")

    _save_briefing(run_log)
    _save_pending_approval(run_log)

    return run_log


def _save_briefing(run_log: dict):
    BRIEFING_PATH.mkdir(parents=True, exist_ok=True)
    path = BRIEFING_PATH / f"briefing_{run_log['run_id']}.json"

    with open(path, "w") as f:
        json.dump(run_log, f, indent=2, cls=NumpyEncoder)
    print(f"[loop] Briefing saved to {path}")


def _save_pending_approval(run_log: dict):

    with open(PENDING_APPROVAL_PATH, "w") as f:
        json.dump(run_log, f, indent=2, cls=NumpyEncoder)
    print(f"[loop] Pending approval saved to {PENDING_APPROVAL_PATH}")


def load_pending_briefing() -> Optional[dict]:
    if PENDING_APPROVAL_PATH.exists():
        with open(PENDING_APPROVAL_PATH) as f:
            return json.load(f)
    return None


def clear_pending_briefing():
    if PENDING_APPROVAL_PATH.exists():
        PENDING_APPROVAL_PATH.unlink()  # removes the file entirely


def _log_mlflow(run_log: dict, experiment_results, reflection: dict):
    try:
        import mlflow

        mlflow.set_experiment("energy-drift-agent")
        with mlflow.start_run(run_name=f"drift-{run_log['run_id']}"):
            mlflow.set_tag(
                "drift_type",
                run_log["steps"].get("diagnosis", {}).get("drift_type", "unknown"),
            )
            mlflow.set_tag("status", run_log["status"])
            mlflow.log_metric("baseline_mae", run_log.get("baseline_mae", 0))
            for r in experiment_results:
                mlflow.log_metric(f"strategy_{r.strategy_id}_mae", r.eval_result.mae)
                mlflow.log_metric(f"strategy_{r.strategy_id}_r2", r.eval_result.r2)
            if reflection.get("improved"):
                best_mae = reflection.get("performance_comparision", {}).get(
                    "best_mae", 0
                )
                mlflow.log_metric("best_mae", best_mae)
            mlflow.log_text(
                json.dumps(run_log, indent=2, cls=NumpyEncoder), "full_run_log.json"
            )
        print("[loop] MLflow run logged")
    except Exception as e:
        print(f"[loop] MLflow logging skipped: {e}")
