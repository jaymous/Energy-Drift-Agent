"""
reflector.py
LLM step 4 of the agent loop - the final reasoning step.

The reflector sees all three experiment results and writes:
1. A plain-English morning briefing for the human operator
2. A recommendation on which stretegy to deploy
3. An honest asssessment of uncertainty
4. The config diff to show the human what would change

This is where the agent cloes the loop and hands control back to human.
"""

import json
from typing import Optional

from agent.diagnoser import DriftReport
from agent.executor import ExperimentResult
from utils import NumpyEncoder, call_llm

REFLECT_SYSTEM = """
You are an MLOPs agent that has just run 3 overnight remeidation experiments on an 
energy demand forecasting model for the Netherlands electricity grid.

Your job is to write clear morning briefing for the human operator.
Be honest - if none of the strategies clearly worked, say so. 
If there is a genuine uncertainty about which strategy to deploy, say so.

The operator is technical but busy. The briefing should be scannable in 60 seconds.

Respond ONLY with a JSON object. No preamble, no markdown fences.

{
    "headline": "One sentence summary of what happened and the recommended action",
    "improved": true,
    "recommended_strategy_id: 2,
    "confidence_in_recommendation": "high",
    "performance_comparison": {
        "baseline_mae": 320.5,
        "best_mae": 271.2,
        "improvement_pct": 15.4
    },
    "what_i_tried": "2-3 sentences describing the 3 strategies and their rationale",
    "why_this_strategy": "2-3 sentences explaining why strategy 2 performed best",
    "caveats": "Honest caveats - e.g. if improvement is small or data window is very short",
    "recommended_monitoring": "What to watch in the next 24-48 hours after deployment",
    "escalate_to_human": false,
    "escalation_reason": null
}
"""


def reflect(
    diagnosis: dict,
    plan: dict,
    experiment_results: list[ExperimentResult],
    drift_report: DriftReport,
    baseline_mae: Optional[float] = None,
) -> dict:
    """
    Step 4 of the agent loop.
    Compare the results, picks the best strategy, writes the morning briefing.
    Returns the full reflection dict including the briefing.
    """
    print("\n [reflector] Reflecting on results...")

    results_text = _format_results(experiment_results)
    user = (
        f"ORIGINAL DRIFT DIAGNOSIS: \n{json.dumps(diagnosis, indent=2, cls=NumpyEncoder)}\n\n"
        f"EXPERIMENT PLAN: \n{plan.get('overall reasoning')}\n\n"
        f"BASELINE MAE: {baseline_mae:.1f} MW \n\n"
        f"EXPERIMENT RESULTS:\n{results_text}"
    )

    raw = call_llm(REFLECT_SYSTEM, user, max_tokens=800)

    try:
        reflection = _parse(raw)
    except Exception as e:
        print(f"[reflector] Parse error: {e}. Using fallback reflection.")
        reflection = _fallback_reflection(experiment_results, baseline_mae)

    # Add the config diff for the recommended strategy
    rec_id = reflection.get("recommended_strategy_id", 1)
    rec_exp = next(
        (r for r in experiment_results if r.strategy_id == rec_id),
        experiment_results[0] if experiment_results else None,
    )
    if rec_exp:
        reflection["recommended_config_changes"] = rec_exp.config_changes
        reflection["recommended_full_config"] = rec_exp.full_config
        reflection["recommended_strategy_name"] = rec_exp.strategy_name

    print(f"[reflector] Headline: {reflection.get('headline')}")
    print(
        f"[reflector] Recommended strategy: {reflection.get('recommended_strategy_id')}"
    )
    print(f"[reflector] Improved: {reflection.get('improved')}")
    return reflection


def _parse(raw: str) -> dict:
    cleaned = (
        raw.strip()
        .removeprefix("```json")
        .removeprefix("```")
        .removesuffix("```")
        .strip()
    )
    return json.loads(cleaned)


def _format_results(results: list[ExperimentResult]) -> str:
    lines = []
    for r in results:
        lines.append(
            f"Strategy {r.strategy_id} — {r.strategy_name}\n"
            f"  Config changes: {json.dumps(r.config_changes, indent=2, cls=NumpyEncoder)}\n"
            f"  MAE:  {r.eval_result.mae:.1f} MW\n"
            f"  RMSE: {r.eval_result.rmse:.1f} MW\n"
            f"  R²:   {r.eval_result.r2:.4f}\n"
            f"  MAPE: {r.eval_result.mape:.2f}%\n"
        )
    return "\n".join(lines)


def _fallback_reflection(results: list[ExperimentResult], baseline_mae: float) -> dict:
    valid = [r for r in results if r.eval_result.mae < 9000]

    if not valid:
        return {
            "headline": "All experiments failed — human review required",
            "improved": False,
            "recommended_strategy_id": 1,
            "confidence_in_recommendation": "low",
            "escalate_to_human": True,
            "escalation_reason": "All experiments failed. Check executor logs.",
            "caveats": "No valid experiment results available.",
        }

    best = min(valid, key=lambda r: r.eval_result.mae)
    improved = best.eval_result.mae < baseline_mae
    improvement_pct = round(
        (baseline_mae - best.eval_result.mae) / baseline_mae * 100, 1
    )

    # ── Derive confidence from what we actually know ──────────────────
    # We cannot claim high confidence because the LLM reflection failed
    # We can only assess how clear-cut the numerical result is

    # How much better is the best strategy than the second best?
    sorted_valid = sorted(valid, key=lambda r: r.eval_result.mae)
    if len(sorted_valid) >= 2:
        second_best_mae = sorted_valid[1].eval_result.mae
        margin = second_best_mae - best.eval_result.mae
        margin_pct = margin / baseline_mae * 100
    else:
        margin_pct = 0.0

    # Confidence logic based purely on numerical evidence
    if not improved:
        # Nothing beat the baseline — confidence in recommendation is meaningless
        confidence = "low"
    elif improvement_pct > 20 and margin_pct > 5:
        # Large improvement AND clear winner over other strategies
        # Still only "medium" — we have no LLM reasoning to justify "high"
        confidence = "medium"
    elif improvement_pct > 5:
        # Modest improvement
        confidence = "low"
    else:
        # Marginal improvement — could be noise
        confidence = "low"

    # ── Build the caveats string honestly ────────────────────────────
    caveats_parts = [
        "Fallback reflection — LLM response could not be parsed.",
        "Recommendation is based solely on MAE comparison with no reasoning.",
    ]
    if improvement_pct < 5:
        caveats_parts.append(
            f"Improvement of {improvement_pct:.1f}% is marginal and may be noise."
        )
    if len(valid) < 3:
        caveats_parts.append(
            f"Only {len(valid)} of 3 experiments produced valid results."
        )

    return {
        "headline": (
            f"Strategy {best.strategy_id} ({best.strategy_name}) "
            f"{'improved' if improved else 'did not improve'} MAE "
            f"by {improvement_pct:.1f}% — fallback recommendation only"
        ),
        "improved": improved,
        "recommended_strategy_id": best.strategy_id,
        "confidence_in_recommendation": confidence,
        "performance_comparison": {
            "baseline_mae": baseline_mae,
            "best_mae": best.eval_result.mae,
            "improvement_pct": improvement_pct,
            "margin_over_second": round(margin_pct, 1)
            if len(sorted_valid) >= 2
            else None,
        },
        "what_i_tried": (
            "Three retraining strategies with different data windows and "
            "weighting schemes. LLM reflection unavailable — results are "
            "based on MAE comparison only."
        ),
        "why_this_strategy": (
            f"Strategy {best.strategy_id} achieved the lowest MAE "
            f"({best.eval_result.mae:.1f} MW) on the holdout set. "
            f"No causal reasoning available — LLM response could not be parsed."
        ),
        "caveats": " ".join(caveats_parts),
        "recommended_monitoring": "Monitor MAE closely for 24-48 hours after deployment.",
        "escalate_to_human": not improved or confidence == "low",
        "escalation_reason": (
            None
            if (improved and confidence != "low")
            else (
                "No strategy improved on baseline."
                if not improved
                else "Low confidence in fallback recommendation — human review advised."
            )
        ),
    }
