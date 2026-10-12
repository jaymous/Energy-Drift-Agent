"""
executor.py
Step 3 of the agent loop - pure code execution, no LLM call required here.

The planner has decided WHAT to try. The executor runs each experiment:
    1. Applies the config changes to train_config.json
    2. Retrains the model on the configured data window
    3. Evaluates on the holdout set
    4. Git-commits the config change
    5. Returns the EvalResult for each strategy

The LLM's jon ended at planning. this module just executes accordingly.
"""

import subprocess
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from model.trainer import (
    EvalResult,
    evaluate,
    load_config,
    log_performance,
    save_config,
    train,
)


@dataclass
class ExperimentResult:
    strategy_id: int
    strategy_name: str
    config_changes: dict
    full_config: dict
    eval_result: EvalResult
    model_path: str


def execute_experiments(
    plan: dict,
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    user_tz: str = "Asia/Singapore",
) -> list[ExperimentResult]:
    """
    Runs all 3 planned experiments sequentially.

    Args:
        plan: Output from planner.plan()
        train_df: Full training dataframe (executor applies window internally)
        holdout_df: Holdout set for evaluation (same for all 3 experiments)

    Returns:
        List of ExperimentResult, one per experiment
    """
    results = []
    baseline_config = load_config()

    for exp in plan.get("experiments", []):
        strategy_id = exp["strategy_id"]
        strategy_name = exp["name"]
        config_changes = exp.get("config_changes", {})

        print(f"\n[executor] Running experiment {strategy_id}: {strategy_name}")
        print(f"[executor] Config changes: {config_changes}")

        # Build experiment config (start from baseline, apply changes)
        exp_config = {
            **baseline_config,
            **config_changes,
        }  # right unpacked key-value pair overwrites the left

        # Save config (this is the file the agent edits)
        save_config(exp_config)
        _git_commit(
            f"experiment {strategy_id}: {strategy_name}{list(config_changes.keys())}"
        )

        # train on the configured window
        try:
            pipeline = train(train_df, config=exp_config, strategy_name=strategy_name)
            result = evaluate(pipeline, holdout_df, config=exp_config)
            result.strategy = strategy_name
            log_performance(result, label=f"experiment_{strategy_id}", user_tz=user_tz)

            print(f"[executor] Strategy {strategy_id}")

            results.append(
                ExperimentResult(
                    strategy_id=strategy_id,
                    strategy_name=strategy_name,
                    config_changes=config_changes,
                    full_config=exp_config,
                    eval_result=result,
                    model_path=str(Path("model") / f"model_strategy_{strategy_id}.pkl"),
                )
            )

            # Save a copy of this strategy's model separately
            import shutil

            src = Path("model/saved_model.pkl")
            dst = Path(f"model/model_strategy_{strategy_id}.pkl")
            if src.exists():
                shutil.copy(src, dst)

        except Exception as e:
            print(f"[executor] Experiment {strategy_id} failed: {e}")
            # Create a failed result so the loop continues
            results.append(
                ExperimentResult(
                    strategy_id=strategy_id,
                    strategy_name=strategy_name,
                    config_changes=config_changes,
                    full_config=exp_config,
                    eval_result=EvalResult(
                        mae=9999,
                        rmse=9999,
                        r2=1,
                        mape=999,
                        n_samples=0,
                        strategy=f"FAILED: {e}",
                    ),
                    model_path="",
                )
            )

    # Restore baseline config after experiments
    save_config(baseline_config)
    return results


def apply_winning_strategy(winning_result: ExperimentResult, train_df: pd.DataFrame):
    """
    Called after human approval - retrain production model with winning config,
    git-comit the final state, and save as the live model.
    """

    print(f"\n[executor] Applying winning strategy: {winning_result.strategy_name}")
    save_config(winning_result.full_config)

    _ = train(
        train_df, config=winning_result.full_config, strategy_name="production"
    )  # pipeline object not used, but it is saved to MODEL_PATH when train function was called
    import shutil

    src = Path(f"model/model_strategy_{winning_result.strategy_id}.pkl")
    dst = Path("model/saved_model.pkl")
    if src.exists():
        shutil.copy(src, dst)

    _git_commit(
        f"APPROVED: deploy strategy {winning_result.strategy_id}"
        f"'{winning_result.strategy_name}' - "
        f"MAE={winning_result.eval_result.mae:.1f} MW"
    )
    print("[executor] Production model updated.")


# this function is now replaced by the new _git_commit function below that handles branch switching and creation
# def _git_commit(message: str):
#     """
#     Auto-commits train_config.json to git - the experiment audit trail.
#     """
#     try:
#         subprocess.run(
#             ["git", "add", "train_config.json"], check=True, capture_output=True
#         )
#         subprocess.run(
#             ["git", "commit", "-m", f"[agent] {message}"],
#             check=True,
#             capture_output=True,
#         )
#     except subprocess.CalledProcessError as e:
#         print(
#             f"[executor] Git is not initialised or no changes have occured resulting in error {e}"
#         )
#         # may want to handle the git initialisation exception by initialising - but need to catch that
#         # specific error


def _git_commit(message: str):
    """
    Auto-commits train_config.json to git - the experiment audit trail..
    Carries the agent's config changes
    to the 'agent-runs' branch, commits them, and safely returns the human
    developer to their original branch.
    """
    config_file = "train_config.json"
    agent_branch = "agent-runs"

    # 1. Find out what branch the human is currently sitting on (e.g., 'main' or 'dev)
    curr_branch = subprocess.run(
        ["git", "branch", "--show-current"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    try:
        # 2. Switch to the agent branch (If it doesn't exist, create it!)
        # Because the config file isn't committed yet, Git carries it over to this branch safely.
        # note that check=False was intentional to handle case where agent_branch doesn't exist
        # triggering if block that creates the branch
        result = subprocess.run(
            ["git", "checkout", agent_branch],
            capture_output=True,
            check=False,
        )
        if result.returncode != 0:
            subprocess.run(
                ["git", "checkout", "-b", agent_branch], check=True, capture_output=True
            )

        # 3. Add and Commit the file to the agent branch
        subprocess.run(["git", "add", config_file], check=True, capture_output=True)

        # We check if there are actually changes to avoid crashing on empty commits
        diff = subprocess.run(["git", "diff", "--cached", "--quiet"], check=False)
        if diff.returncode != 0:
            subprocess.run(
                ["git", "commit", "-m", f"[agent] {message}"],
                check=True,
                capture_output=True,
            )
            print(f"[Executor] Agent committed successfully to '{agent_branch}'.")
        else:
            print("[Executor] No configuration changes to commit.")

    except subprocess.CalledProcessError as e:
        print(f"[Executor] Agent commit failed: {e}")

    finally:
        # 4. ALWAYS switch back to the human's branch, even if the commit fails!
        if curr_branch and curr_branch != agent_branch:
            subprocess.run(
                ["git", "checkout", curr_branch], check=True, capture_output=True
            )


def results_summary(results: list[ExperimentResult]) -> str:
    """
    Returns a compact multi-line summary of all experiment results.
    """
    lines = []
    for r in results:
        lines.append(
            f"Strategy {r.strategy_id} ({r.strategy_name}):"
            f"MAR={r.eval_result.mae:.1f} MW, "
            f"R²={r.eval_result.r2:.3f}"
        )

    return "\n".join(lines)


def pick_best(results: list[ExperimentResult]) -> ExperimentResult:
    """
    Returns the experiment with the lowest MAE (ignoring failed runs).
    """
    valid = [r for r in results if r.eval_result.mae < 9000]
    if not valid:
        raise ValueError("All experiments failed - cannot pick best.")
    return min(valid, key=lambda r: r.eval_result.mae)
