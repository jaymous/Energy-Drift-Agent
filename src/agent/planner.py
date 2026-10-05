"""
planner.py
LLM step 2 of the agent loop.

Given the diagnosis, the planner designs exactly 3 remediatio experiments.
Each experiment is a concrete train_cofnig.json modification the executor will run.
The planner reasons about which strategies are the most likely to work given the drift type.

Note:
Rationale behind various parameters:
- Covariate Shift (longer window + recency weighting):
    Past data is usually still valuable (model should know what normal temperature range looks like)
    For e.g. heatwave occurs, the model retrains on most recent days - but once the heatwave ends, the model
    predictions become immediately terrible. To prevent that, we still use a large time horizon training set
    with higher recency weighting.

- Concept Drift (short window + recency weighting):
    Concept drift points to fundamental r/s changes between features and target variable and old data becomes
    actively harmful - it teaches the model a r/s that no longer exists. Training only on recent data is the right call
    even if it means higher variance. E.g. heat pump adoption

    NOT IMPLEMENTED YET: once concept drift stabilises, we can continue to retrain the model on incoming data to extend the time
    horizon which would then generalise and reduce variance.

- Label drift (medium window with rebalancing):
    Need enough history to learn relationship but also focus on new demand level. E.g. Energy intensive industry shutdown

"""

import json
import os

import requests

from model.trainer import load_config
from monitoring.drift_detector import DriftReport
from utils import NumpyEncoder, call_llm

PLANNER_SYSTEM = """
You are an expert MLOps agent for an energy demand forecasting system (Netherlands electricity grid).
You have diagnosed a drift event. Now design exactly 3 remediation experiments to run overnight.

Each experiment is a modification to train_config.json The executor will run each one, retrain the model, and 
evaluate on a holdout set. You will then reflect on the results.

AVAILABLE CONFIG KEYS AND WHAT THEY DO:
- data_window_days (int): how many recent days of data to train on.
  Smaller = focuses on recent distribution. Larger = more stable but slower to adapt.
- sample_weights ("uniform" | "recency" | "class_balance"):
  "recency" = exponential decay, recent samples get higher weight.
- recency_weight_exp (float 0.001-0.05): strength of recency weighting.
  Higher = more aggressive recency bias.
- features_to_drop (list of strings): feature names to exclude from training.
  use to remove features that are heavily drifted but not causally important.
- n_estimators (int): number of trees. More = stable but slower.
- min_samples_leaf (int): regularisation. Higher = less overfitting.
- model_type ("random_forest" | "xgboost"): model architecture.

STRATEGY DESIGN RULES:
- Each strategy must be meaningfully different from the others.
- Strategy 1: the most conservative fix (smallest change from baseline).
- Strategy 2: the recommended fix (your best guess based on drift type).
- Strategy 3: the most aggressive fix (accept higher variance for lower bias).

DRIFT TYPE x SEVERITY → CONFIG DECISION MATRIX:

COVARIATE drift:
  low:    data_window_days=None, sample_weights="recency", recency_weight_exp=0.01
          (use all data, gentle recency bias)
  medium: data_window_days=90,  sample_weights="recency", recency_weight_exp=0.02
          (3 months, moderate recency bias)
  high:   data_window_days=60,  sample_weights="recency", recency_weight_exp=0.03
          (2 months, strong recency bias)
  NOTE: never use windows shorter than 30 days for covariate drift —
        the model needs to remember normal conditions will return

CONCEPT drift:
  low:    data_window_days=30,  sample_weights="recency", recency_weight_exp=0.02
  medium: data_window_days=14,  sample_weights="recency", recency_weight_exp=0.03,
          min_samples_leaf=15
  high:   data_window_days=7,   sample_weights="recency", recency_weight_exp=0.05,
          min_samples_leaf=20
  NOTE: short windows are CORRECT for concept drift — old relationship is wrong.
        Compensate for small sample size with higher min_samples_leaf.

LABEL drift:
  low:    data_window_days=90,  sample_weights="class_balance"
  medium: data_window_days=60,  sample_weights="class_balance"
  high:   data_window_days=30,  sample_weights="class_balance"
  NOTE: do NOT use short windows for label drift — the X→y relationship
        is intact and the model needs history to learn it properly.
        Class balance weighting handles the distribution shift.

DATA QUALITY drift:
  any:    flag_human_only=True — never retrain on corrupted data

Respond ONLY with a JSON object. NO preamble, no markdown fences.

{
    "overall_reasoning": "2-3 sentences on why you chose these strategies given the diagnosis",
    "flag_human_only": false,
    "experiments": [
    {    
        "strategy_id": 1,
        "name": "Conservative fresh window",
        "hypothesis": "One sentence: what you expect this to fix and why",
        "config_changes": {
            "data_window_days": 120,
            "sample_weights": "uniform"},
        "expected_outcome": "brief expectation"
    },
    {
        "strategy_id": 2,
        "name": "Recency-weighted retraining",
        "hypothesis": "...",
        "config_changes": {
            "data_window_days": 90,
            "sample_weights": "recency",
            "recency_weight_exp: 0.02
        },
        "expected_outcome": "..."
    },
    {
        "strategy_id": 3,
        "name": "Drop drifted features + short window",
        "hypothesis": "...",
        "config_changes": {
            "data_window_days": 14,
            "features_to_drop": ["temperature_c", "temp_x_hour"],
            "sample_weights": "recency",
            "recency_weight_exp: 0.03
        },
        "expected_outcome": "..."
    }
    ]
}

"""


def plan(diagnosis: dict, drift_report: DriftReport) -> dict:
    """
    Step 2 of the agent loop.
    Design 3 experiments based on the diagnosis.
    Returns the plan dict with a list of experiments.
    """
    print("\n [planner] Deisgning experiments...")

    current_config = load_config()

    user = (
        f"DIAGNOSIS:\n{json.dumps(diagnosis, indent=2, cls=NumpyEncoder)}"
        f"DRIFT REPORT SUMMARY:\n{drift_report.to_agent_prompt()}\n\n"
        f"CURRENT TRAIN CONFIG:\n{json.dumps(current_config, indent=2, cls=NumpyEncoder)}"
    )

    raw = call_llm(PLANNER_SYSTEM, user, max_tokens=1000)

    try:
        plan_result = _parse(raw)
    except Exception as e:
        print(f"[planner] Parse error: {e}. Using falback plan.")
        plan_result = _fallback_plan(diagnosis)

    print(f"[planner] Overall reasoning: {plan_result.get('overall_reasoning')}")
    for exp in plan_result.get("experiments", []):
        print(f"[planner] Strategy {exp['strategy_id']}: {exp['name']}")
        print(f"          Config changes: {exp['config_changes']}")

    return plan_result


def _parse(raw: str) -> dict:
    cleaned = (
        raw.strip()
        .removeprefix("```json")
        .removeprefix("```")
        .removesuffix("```")
        .strip()
    )
    result = json.loads(cleaned)
    # Validate structure
    assert "experiments" in result, (
        "Missing 'experiments' key"
    )  # these assert statements are only for production for now, will need a try, except block later if really needed
    assert len(result["experiments"] == 3), "Expected exactly 3 experiments"
    return result


def _fallback_plan(diagnosis: dict) -> dict:
    """
    Safe fallback if LLM response can't be parsed.
    """
    drift_type = diagnosis.get("drift_type", "covariate")

    if drift_type == "concept":
        windows = [14, 7, 7]
        weights = ["uniform", "recency", "recency"]
        exps_val = [0.0, 0.02, 0.04]
    elif drift_type == "label":
        windows = [30, 21, 14]
        weights = ["class_balance", "class_balance", "recency"]
        exps_val = [0.0, 0.01, 0.03]
    else:  # covriate or default
        windows = [120, 90, 60]
        weights = ["uniform", "recency", "recency"]
        exps_val = [0.0, 0.01, 0.03]

    return {
        "overall_reasoning": f"Fallback plan for {drift_type} drift.",
        "flag_human_only": drift_type == "data_quality",
        "experiments": [
            {
                "strategy_id": i + 1,
                "name": f"Strategy {i + 1}: {w} / {windows[i]}d window",
                "hypothesis": f"Retraining on {windows[i]} days with {w} weights",
                "config_changes": {
                    "data_window_days": windows[i],
                    "sample_weights": w,
                    "recency_weights_exp": exps_val[i],
                },
                "expected_outcome": "Improved MAE on current distirbution",
            }
            for i, w in enumerate(weights)
        ],
    }
