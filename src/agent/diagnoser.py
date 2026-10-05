"""
diagnoser.py
LLM step 1 of the agent loop.

Reads the Evidently drift report + optional tool outputs and produces
a structured diagnosis: what TYPE of drift is this, how severe, and how confident is
the agent in its assessment.

the agent autonomously decides whether to call tools (weather, feature importances, performance history)
before committing to a diagnosis.
"""

import json
import os
from typing import Optional

import requests

from monitoring.drift_detector import DriftReport
from utils import call_llm

DIAGNOSE_SYSTEM = """
You are an expert MLOps agent specialising in energy demand forecastinf for the Netherlands.
Your job is to diagnose data drift in a deployed electricity demand forecasting model.

You have access to three tools you can call BEFORE making your diagnosis:
- get_weather_context    - recent NL weather anomalies (call this first, almost always)
- get_feature_importances - which features matter most to the model
- get_performance_hisotry - historical MAE trend (sudden vs gradual degradation) 

DRIFT TYPE DEFINITIONS:
- covariate:    Input feature distributions shifted but the X→y relationship is intact.
                Common cause: seasonal temperature change (beyond annual level frequency), 
                heatwave, coldsnap.
                Response: retrain on fresh data window (new distribution is valid).
- concept:      The relationship between inputs and target has fundamentally changed. 
                Common cause: heat pump adoption changing temp-demand curve,
                EV charging load, industrial shift pattern change.
                Response: retrain urgently on very recent data only.
- label:        Overall demand level shifted signficantly (mean shift in target).
                Common cause: industrial shutdown, major holiday period, grid changes.
                Response: retrain with class reweighting or fresh window.
- data quality: Statistical anomalies that look like sensor/pipeline failure.
                Signs: extreme outliers. physically impossible values (temp > 60 degree Celsius),
                multiple features showing simultaneous extreme shifts.
                Response: DO NOT RETRAIN - fix the pipeline first. 
- none:         Statistical noise. No operationally significant drift.
                Response: No retraining needed. Just continue monitoring.

CONFIDENCE RULES:
- High (>0.8): Multiple consistent signals. weather context confirms, clear pattern
- Medium (0.5 - 0.8): Some ambiguity, mixed signals
-Low (<0.5): Genuinely unclear - recommend human review

YOU MUST call at least get_weather_context before diagnosing temperature-related drift.

Respond ONLY with a json object. No preamble, no markdown fences, no explanation outside JSON.

{
"tools_to_call": ["get_weather_context", "get_feature_importances"],
"drift_type": "covariate",
"severity": "medium",
"confidence": 0.82,
"reasoning": "2-3 sentences explaining the diagnosis with reference to specific features and tool outputs",
"key_features_affected": ["temperature_c", "temp_x_hour"],
"requires_immediate_action": true,
"environment_explanation: "brief note on what real-world event likely caused this"
}
"""


def diagnose(drift_report: DriftReport) -> dict:
    """
    Step 1 of the agent loop.
    The agent reads the drift report, autonomously calls tools, then produce a diagnosis.
    Returns the diagnosis dict.
    """
    print("\n [diagnoser] Starting diagnosis ...")

    # First LLM call: ask wchih tool to call
    tool_decision = _get_tool_decision(drift_report)
    tools_to_call = tool_decision.get(
        "tools_to_call", ["get_weather_context"]
    )  # this safety net is required in case LLM's response could not get parsed: response not completely deterministic

    # Execute the tools the agent requested
    tool_results = {}
    for tool_name in tools_to_call:
        print(f"[diagnoser] Calling tool: {tool_name}")
        tool_results[tool_name] = call_tool(tool_name)

    # Second LLM call: diagnose with full context
    diagnosis = _get_diagnosis(drift_report, tool_results)
    print(
        f"[diagnoser] Diagnosis: {diagnosis.get('drift_type')} | "
        f"severity={diagnosis.get('severity')} | "
        f"confidence={diagnosis.get('confidence')}"
    )
    print(f"[diagnoser] Reasoning: {diagnosis.get('reasoning')}")

    return diagnosis


def _get_tool_decision(drift_report: DriftReport) -> dict:
    """
    First passs: ask agent which tools it needs before diagnosing.
    """
    system = """
You are an MLOps agent. Given a drift report, decide which diagnostic tools to call before making your final diagnosis.
Respond ONLY with JSON:
{"tools_to_call": ["tool_name_1", "tool_name_2"]}
Available tools: get_weather_context, get_feature_importances, get_performance_history
Always call get_weather_context if temperature features drifted.
"""
    user = f"Drift report:\n{drift_report.to_agent_prompt()}"
    raw = call_llm(system, user, max_tokens=200)
    try:
        return json.loads(raw)
    except Exception:
        print(
            " [diagnoser] Non-determinstic error occured during parsing of LLM agent output"
        )
        return {
            "tools_to_call": [
                "get_weather_context",
                "get_feature_importances",
                "get_performance_history",
            ]
        }


def _get_diagnosis(drift_report: DriftReport, tool_results: Optional[dict]) -> dict:
    """
    Full diagnosis with drift report + tool results.
    """
    from utils import NumpyEncoder

    tool_output_str = (
        json.dumps(tool_results, indent=2, cls=NumpyEncoder)
        if tool_results
        else "No tools called"
    )
    user = (
        f"DRIFT REPORT:\n{drift_report.to_agent_prompt()}\n\n"
        f"TOOL OUTPUTS:\n{tool_output_str}"
    )
    raw = call_llm(DIAGNOSE_SYSTEM, user, max_tokens=600)
    try:
        result = json.loads(raw)
        result["tool_outputs"] = tool_results
        return result
    except json.JSONDecodeError:
        # Strip markdown fences if present and retry
        cleaned = (
            raw.strip()
            .removeprefix("```json")
            .removeprefix("```")
            .removesuffix("```")
            .strip()
        )
        try:
            result = json.loads(cleaned)
            result["tool_outputs"] = tool_results
            return result
        except Exception:
            return {
                "drift_type": "unknown",
                "severity": "medium",
                "confidence": 0.3,
                "reasoning": f"LLM response could not be parsed. Raw: {raw[:200]}",
                "requires_immediate_action": False,
                "key_feautres_affected": [],
                "tools_outputs": tool_results,
            }
