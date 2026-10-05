
Limitations of this project:

1. Determining whether dataset has drifted

    - __Question__: <br>
    in drift_detector.py, in detect_drift, we set the attribute dataset_drifted = (drift_share > 0.2) in the _ks_fallback function. in _evidently function,
     it was set using evidently report itself as in `dataset_drifted =  drift_data.get("dataset_drift" False)` my question is how does evidently determine if
      the whole dataset has drifted? also in `_ks_fallback`, having more than 20% of the features being drifted is the threshold to set dataset_drifted. i am wondering 
      why is that the limit? if i have maybe 10% of the features being drifted, that is still significant no? if i just had one feature that drifted a lot, i think that 
      is still significant?

    - __Claude's Answer__: <br>
        Excellent observations. You've identified real limitations in both approaches. Let me address each part precisely.

        ---

        ## How Evidently determines dataset_drift

        Evidently uses a configurable share threshold internally. By default it declares the dataset as drifted when more than 50% of features show statistically significant drift. This is actually more conservative than the 20% threshold used in the KS fallback — Evidently requires a majority of features to drift before declaring a dataset-level problem.

        The reasoning behind Evidently's 50% default is that individual feature drift is common and often harmless. If only 2 out of 22 features drift slightly, it might just be statistical noise across many simultaneous hypothesis tests (the multiple comparisons problem we discussed earlier). Requiring a majority provides stronger evidence that something systematic has changed.

        You can override this in Evidently:

        ```python
        from evidently.metric_preset import DataDriftPreset

        # Lower threshold — more sensitive
        report = Report(metrics=[DataDriftPreset(drift_share_threshold=0.1)])

        # Higher threshold — more conservative  
        report = Report(metrics=[DataDriftPreset(drift_share_threshold=0.3)])
        ```

        ---

        ## Why 20% in the KS fallback is arbitrary

        You're right to question it. The 20% threshold was a reasonable heuristic but has no rigorous justification. It sits between "too sensitive" (any single feature drift triggers alarm) and "too conservative" (majority must drift). But it doesn't account for:

        - Which features drifted (important vs unimportant)
        - How severely they drifted (p=0.049 vs p=0.0001)
        - Whether the drifted features are correlated

        ---

        ## Your second point — this is the real limitation

        You've identified a fundamental problem with threshold-based dataset drift decisions. Both approaches (20% share, 50% share) ignore two critical dimensions:

        **Dimension 1 — Feature importance**

        If `demand_lag_1h` drifts (importance=0.21) that is far more significant than if `precipitation_mm` drifts (importance=0.003). A simple feature share metric treats them identically.

        **Dimension 2 — Drift severity**

        A feature with p=0.0001 and mean shift of +9.5°C is far more concerning than a feature with p=0.04 and mean shift of +0.1°C. A binary drifted/not-drifted classification throws away this information.

        Your specific example — one feature drifting severely — is exactly where threshold-based approaches fail. If `temperature_c` shifts by 15°C (catastrophic for an energy model), the dataset drift verdict depends entirely on whether that one feature pushes you past the share threshold.

        ---

        ## A better approach — importance-weighted drift score

        Instead of counting features, weight by importance and severity:

        ```python
        def compute_weighted_drift_score(
            features: List[FeatureDrift],
            feature_importances: dict
        ) -> float:
            """
            Computes a weighted drift score that accounts for both
            feature importance and drift severity.

            Returns a score between 0 and 1.
            Higher = more concerning drift.
            """
            total_importance = sum(feature_importances.values())
            if total_importance == 0:
                return 0.0

            weighted_score = 0.0
            for feat in features:
                importance = feature_importances.get(feat.name, 0.0)

                if not feat.drifted:
                    continue

                # Severity component: lower p-value = higher severity
                # -log(p) transforms p=0.05 → 3.0, p=0.001 → 6.9, p=0.0001 → 9.2
                import math
                severity = -math.log(max(feat.p_value, 1e-10))

                # Normalise severity to 0-1 range (cap at p=1e-10)
                severity_normalised = min(severity / 23.0, 1.0)

                # Weight by feature importance
                importance_weight = importance / total_importance

                weighted_score += importance_weight * severity_normalised

            return round(weighted_score, 4)
        ```

        Then your dataset drift decision becomes:

        ```python
        weighted_score = compute_weighted_drift_score(features, feature_importances)

        # More nuanced thresholds
        if weighted_score > 0.3:
            dataset_drifted = True
            severity = "high"
        elif weighted_score > 0.1:
            dataset_drifted = True
            severity = "medium"
        elif weighted_score > 0.05:
            dataset_drifted = True
            severity = "low"
        else:
            dataset_drifted = False
            severity = "none"
        ```

        This approach:

        - A single important feature drifting severely → high score → dataset_drifted=True
        - Many unimportant features drifting mildly → low score → dataset_drifted=False
        - The one feature (demand_lag_1h, importance=0.21) drifting with p=0.0001:
        ```
        severity_normalised ≈ 9.2 / 23 = 0.40
        importance_weight   = 0.21
        contribution        = 0.21 * 0.40 = 0.084
        weighted_score      = 0.084 → medium drift
        ```
        - Ten unimportant features (each importance=0.001) drifting with p=0.04:
        ```
        severity_normalised ≈ 3.0 / 23 = 0.13
        importance_weight   = 0.001 each
        contribution        = 10 * (0.001 * 0.13) = 0.0013
        weighted_score      = 0.0013 → no meaningful drift
        ```

        ---

        ## The honest limitation of the weighted approach

        It requires feature importances to be available before drift detection runs. In the current architecture, feature importances come FROM the trained model, and drift detection feeds INTO the agent loop that decides whether to retrain. This creates a dependency:

        ```
        drift detection → needs importances → from model
        model retraining → triggered by drift detection
        ```

        For the initial drift report this is fine — you load the production model's importances. For edge cases where no model exists yet, you fall back to equal weighting (same as the current 20% threshold approach).

        ---

        ## What to implement in your rebuild

        For the minimal version, keep the simple share threshold but add the importance annotation to the drift report so the agent can reason about it. The weighted score is a Phase 2 improvement — add it when you upgrade to the importance-weighted architecture alongside better prompt engineering.

        Document the limitation clearly in your README:

        ```
        Current implementation uses a fixed feature share threshold (20%) 
        to determine dataset-level drift. A more robust approach would use 
        an importance-weighted drift score that accounts for both which 
        features drifted and how severely. This is planned for Phase 2.
        ```

        That note, combined with your ability to explain the limitation in an interview, is more impressive than silently implementing the simpler approach.

2. Agent loop not triggered if % of features drifted less than 0.2 (`ks_fallback`) or 0.5 (`_evidently`)
    - __Question__:<br>
    can you double check that whenever we inject drift using the inject_drift function in feature_engineer.py, we are changing more than 50% of the features available? otherwise our inject_drift can will never trigger the agent loop and which kind of defeats the purpose of this project. please check for all types of drift

    - __Claude's Answer__:<br>
    Good thinking. Let me trace through each drift type precisely and count which features change.

---

## The full feature list (22 features)

```
1.  hour
2.  day_of_week
3.  month
4.  day_of_year
5.  is_weekend
6.  is_holiday
7.  hour_sin
8.  hour_cos
9.  month_sin
10. month_cos
11. demand_lag_1h
12. demand_lag_24h
13. demand_lag_168h
14. rolling_mean_24h
15. rolling_std_24h
16. rolling_mean_7d
17. temperature_c
18. wind_speed_kmh
19. cloud_cover_pct
20. precipitation_mm
21. temp_x_hour
22. temp_squared
```

---

## Covariate drift

```python
df["temperature_c"] += magnitude * 8.0
df["temp_x_hour"]    = df["temperature_c"] * df["hour"]
df["temp_squared"]   = df["temperature_c"] ** 2

# After your bug fix:
df["demand_lag_1h"]    = df["demand_mw"].shift(1)
df["demand_lag_24h"]   = df["demand_mw"].shift(24)
df["demand_lag_168h"]  = df["demand_mw"].shift(168)
df["rolling_mean_24h"] = df["demand_mw"].shift(1).rolling(24).mean()
df["rolling_std_24h"]  = df["demand_mw"].shift(1).rolling(24).std()
df["rolling_mean_7d"]  = df["demand_mw"].shift(1).rolling(168).mean()
```

Features that actually SHIFT their distribution:

```
temperature_c     ✅ shifts by +8°C
temp_x_hour       ✅ shifts because temperature_c changed
temp_squared      ✅ shifts because temperature_c changed
demand_lag_1h     ✅ shifts because demand_mw changed
demand_lag_24h    ✅ shifts because demand_mw changed
demand_lag_168h   ✅ shifts because demand_mw changed
rolling_mean_24h  ✅ shifts because demand_mw changed
rolling_std_24h   ✅ shifts (variance changes with new demand level)
rolling_mean_7d   ✅ shifts because demand_mw changed
```

That is 9 out of 22 features = **40.9%**

This is BELOW the 50% Evidently threshold. It would likely NOT trigger `dataset_drifted=True` using Evidently's default. It WOULD trigger your 20% KS fallback threshold.

---

## Concept drift

```python
extra_demand = magnitude * 200 * np.maximum(df["temperature_c"] - 15, 0)
df["demand_mw"] += extra_demand

# After your bug fix:
df["demand_lag_1h"]    = df["demand_mw"].shift(1)
df["demand_lag_24h"]   = df["demand_mw"].shift(24)
df["demand_lag_168h"]  = df["demand_mw"].shift(168)
df["rolling_mean_24h"] = df["demand_mw"].shift(1).rolling(24).mean()
df["rolling_std_24h"]  = df["demand_mw"].shift(1).rolling(24).std()
df["rolling_mean_7d"]  = df["demand_mw"].shift(1).rolling(168).mean()
```

Features that shift:

```
demand_lag_1h     ✅ demand changed
demand_lag_24h    ✅ demand changed
demand_lag_168h   ✅ demand changed
rolling_mean_24h  ✅ demand changed
rolling_std_24h   ✅ demand changed
rolling_mean_7d   ✅ demand changed
```

Temperature features do NOT shift — concept drift changes the demand response to temperature, not temperature itself.

That is 6 out of 22 features = **27.3%**

This BARELY passes the 20% KS fallback. It would NOT trigger Evidently's 50% threshold.

---

## Label drift

```python
df["demand_mw"] *= (1 - magnitude * 0.10)

# After your bug fix:
df["demand_lag_1h"]    = df["demand_mw"].shift(1)
df["demand_lag_24h"]   = df["demand_mw"].shift(24)
df["demand_lag_168h"]  = df["demand_mw"].shift(168)
df["rolling_mean_24h"] = df["demand_mw"].shift(1).rolling(24).mean()
df["rolling_std_24h"]  = df["demand_mw"].shift(1).rolling(24).std()
df["rolling_mean_7d"]  = df["demand_mw"].shift(1).rolling(168).mean()
```

Features that shift:

```
demand_lag_1h     ✅ demand scaled down
demand_lag_24h    ✅ demand scaled down
demand_lag_168h   ✅ demand scaled down
rolling_mean_24h  ✅ demand scaled down
rolling_std_24h   ✅ proportionally smaller
rolling_mean_7d   ✅ demand scaled down
```

That is 6 out of 22 features = **27.3%**

Same situation as concept drift — passes 20% KS fallback but NOT Evidently's 50%.

---

## Data quality drift

```python
bad_idx = rng.choice(n, size=int(n * 0.15), replace=False)
df.loc[bad_idx, "temperature_c"] = rng.uniform(80, 120, len(bad_idx))
df["temp_x_hour"]  = df["temperature_c"] * df["hour"]
df["temp_squared"] = df["temperature_c"] ** 2
```

Features that shift:

```
temperature_c  ✅ extreme outliers introduced
temp_x_hour    ✅ because temperature_c changed
temp_squared   ✅ because temperature_c changed
```

That is 3 out of 22 features = **13.6%**

This does NOT pass even the 20% KS fallback threshold.

---

## Summary table

| Drift type | Features changed | Share | Passes KS 20% | Passes Evidently 50% |
|---|---|---|---|---|
| Covariate | 9/22 | 40.9% | ✅ Yes | ❌ No |
| Concept | 6/22 | 27.3% | ✅ Yes | ❌ No |
| Label | 6/22 | 27.3% | ✅ Yes | ❌ No |
| Data quality | 3/22 | 13.6% | ❌ No | ❌ No |

**Critical finding: none of the four drift types reliably trigger Evidently's default 50% threshold. Data quality drift doesn't even trigger the 20% KS fallback.**

---

## Why this happens

The 22 features are dominated by time features (hour, day_of_week, month, day_of_year, is_weekend, is_holiday, hour_sin, hour_cos, month_sin, month_cos) — 10 features that NEVER change under any drift injection because drift doesn't affect what time of day it is.

These 10 stable features dilute the drift signal significantly. Only 12 features can possibly drift (the weather and demand-derived features), and your injections affect subsets of those 12.

---

## The fixes

**Fix 1 — Lower Evidently's threshold**

```python
report = Report(metrics=[DataDriftPreset(drift_share_threshold=0.15)])
```

This makes Evidently declare dataset drift when 15% of features drift — matching your 20% KS fallback more closely and allowing concept, label, and covariate drift to trigger it.

**Fix 2 — Increase drift magnitude for simulation**

```python
# More aggressive injection ensures statistical tests detect drift reliably
current_df = inject_drift(current_base, drift_type=drift_type, magnitude=2.0)
```

With `magnitude=2.0`, covariate drift shifts temperature by +16°C, making the KS test p-values extremely small and ensuring detection.

**Fix 3 — Fix data quality drift detection**

Data quality drift only affecting 3 features is actually realistic — a sensor fault typically affects specific sensors. But 13.6% won't trigger your 20% threshold. The fix: detect data quality drift differently — not by feature share but by checking for physically impossible values:

```python
def _check_data_quality(ref, cur, feature_cols, timestamp) -> Optional[DriftReport]:
    """
    Separate check for data quality issues — physically impossible values.
    Runs BEFORE the KS test so sensor faults are caught even with few drifted features.
    """
    quality_issues = []
    
    # Check temperature for physically impossible values
    if "temperature_c" in cur.columns:
        impossible_temps = (cur["temperature_c"] > 60) | (cur["temperature_c"] < -40)
        pct_impossible = impossible_temps.mean()
        if pct_impossible > 0.05:   # more than 5% of readings impossible
            quality_issues.append(
                f"temperature_c: {pct_impossible:.1%} of values outside "
                f"physical range (-40°C to 60°C)"
            )

    # Check demand for physically impossible values
    if "demand_lag_1h" in cur.columns:
        impossible_demand = (cur["demand_lag_1h"] < 0)
        if impossible_demand.any():
            quality_issues.append("demand values contain negatives — impossible")

    if quality_issues:
        # Return a data quality report immediately without running KS tests
        return _make_data_quality_report(quality_issues, timestamp)
    
    return None  # No data quality issues — proceed with normal drift detection
```

Then in `detect_drift()`:

```python
def detect_drift(...) -> DriftReport:
    # Check data quality FIRST before running statistical tests
    quality_report = _check_data_quality(reference, current, feature_cols, timestamp)
    if quality_report is not None:
        return quality_report
    
    # Normal drift detection
    try:
        return _detect_with_evidently(...)
    except ImportError:
        return _detect_with_ks_test(...)
```

---

## For your minimal rebuild

Implement all three fixes:

1. Set Evidently threshold to 0.15 instead of default 0.50
2. Default magnitude to 2.0 in `inject_drift()` for simulation
3. Add the physical impossibility check for data quality drift before the KS test

This ensures all four drift types reliably trigger the agent loop, which is essential for the project to demonstrate its full value.


2. Current project agent is stateless

    - __Question__: <br>
    does the agent in this project have any past memory of what has been done? is it stateful or stateless? personally i am thinking it should stateful so that is aware of what happened in the past and learn from its own experience? looking solely at this function:

    ```python
    def _call_llm(system: str, user: str, max_tokens: int = 600) -> str:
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
    ```

    is it stateless?

    - __Claude's Answer__: <br>
        Yes, completely stateless. And you've identified a real limitation. Let me explain both precisely.

        ---

        ## Why it's stateless

        Looking at the API call:

        ```python
        "messages": [{"role": "user", "content": user}],
        ```

        There is only ONE message in the conversation history — the current user message. Every call to `_call_llm()` starts a completely fresh conversation with no knowledge of anything that happened before. The LLM has no memory of:

        - Previous drift events it diagnosed
        - Which strategies worked or failed in past runs
        - Whether it made the same mistake repeatedly
        - What the system looked like a week ago

        Each overnight run is epistemically identical to the first run. The agent cannot learn from experience.

        ---

        ## The four types of memory an agent can have

        This is worth understanding precisely because they solve different problems:

        **1. In-context memory (within one agent run)**

        Information passed in the current prompt. Your agent already has this — it passes the drift report, tool outputs, and diagnosis into each subsequent step. Within one overnight run, the planner knows what the diagnoser concluded. The reflector knows what all three experiments produced.

        ```python
        # Already implemented — diagnosis feeds into planning
        user_message = (
            f"DIAGNOSIS:\n{json.dumps(diagnosis, indent=2)}\n\n"
            f"DRIFT REPORT:\n{drift_report.to_agent_prompt()}"
        )
        ```

        **2. External memory (across runs)**

        Information stored in files or databases that persists between runs. The agent reads this at the start of each run to understand historical context. This is what your agent is missing.

        **3. In-weights memory**

        Knowledge baked into the model through fine-tuning. Requires retraining the LLM itself. Not practical for your project.

        **4. In-cache memory**

        Storing and reusing computation (KV cache). Infrastructure-level optimisation, not relevant here.

        ---

        ## What stateful memory would give your agent

        Your agent currently answers: "given this drift report, what should I do?"

        A stateful agent could answer: "given this drift report AND knowing that last month's concept drift was resolved by a 14-day window, AND that strategy 3 has never beaten strategy 2 for covariate drift in this system, what should I do?"

        Concretely:

        ```
        Run 1 (January):  covariate drift → strategy 2 (21-day recency) worked, MAE improved 34%
        Run 2 (February): covariate drift → agent has no memory of January → tries same experiments from scratch
        Run 3 (March):    covariate drift → agent has no memory of January or February → same again
        ```

        With memory:

        ```
        Run 3 (March):    covariate drift → agent reads: "previous covariate events resolved by
                        21-day recency window (2/2 success rate)" → immediately recommends
                        this as strategy 2, skips ineffective alternatives
        ```

        ---

        ## How to implement external memory

        The simplest approach uses your existing briefing JSON files. The agent already saves every run to `agent/briefings/`. Adding memory is just feeding relevant past briefings into the prompt.

        **Step 1 — Create a memory retrieval function:**

        ```python
        def load_relevant_history(drift_type: str, n_recent: int = 5) -> list:
            """
            Loads the N most recent briefings for the same drift type.
            Returns a list of dicts summarising what happened and what worked.
            """
            briefing_dir = Path("agent/briefings")
            if not briefing_dir.exists():
                return []

            relevant = []
            # Sort by most recent first
            for path in sorted(briefing_dir.glob("*.json"), reverse=True):
                try:
                    with open(path) as f:
                        b = json.load(f)

                    # Only include runs with the same drift type
                    diagnosed_type = (b.get("steps", {})
                                    .get("diagnosis", {})
                                    .get("drift_type"))
                    if diagnosed_type != drift_type:
                        continue

                    # Extract the key facts: what was tried, what worked
                    reflection = b.get("morning_briefing", {})
                    execution  = b.get("steps", {}).get("execution", [])

                    relevant.append({
                        "date":               b.get("run_id", "")[:8],
                        "drift_type":         diagnosed_type,
                        "severity":           b.get("steps", {}).get("diagnosis", {}).get("severity"),
                        "winning_strategy":   reflection.get("recommended_strategy_id"),
                        "winning_config":     reflection.get("recommended_config_changes"),
                        "improvement_pct":    reflection.get("performance_comparison", {}).get("improvement_pct"),
                        "improved":           reflection.get("improved"),
                        "strategy_results":   [
                            {
                                "id":  e["strategy_id"],
                                "mae": e["eval"]["mae"]
                            }
                            for e in execution
                        ]
                    })

                    if len(relevant) >= n_recent:
                        break

                except Exception:
                    continue

            return relevant
        ```

        **Step 2 — Format memory for the prompt:**

        ```python
        def format_memory_for_prompt(history: list) -> str:
            """
            Converts historical runs into a readable text block for the LLM prompt.
            """
            if not history:
                return "No previous runs found for this drift type."

            lines = [f"HISTORICAL CONTEXT ({len(history)} previous runs of this drift type):"]
            for run in history:
                status = "✅ improved" if run["improved"] else "❌ did not improve"
                lines.append(
                    f"  {run['date']}: severity={run['severity']}, "
                    f"winning strategy={run['winning_strategy']} "
                    f"({run['winning_config']}), "
                    f"improvement={run['improvement_pct']:.1f}% {status}"
                )

            # Summarise what consistently works
            successful = [r for r in history if r["improved"]]
            if successful:
                from collections import Counter
                winning_ids = Counter(r["winning_strategy"] for r in successful)
                most_common = winning_ids.most_common(1)[0]
                lines.append(
                    f"\nPattern: Strategy {most_common[0]} has worked best "
                    f"{most_common[1]}/{len(successful)} successful runs."
                )

            return "\n".join(lines)
        ```

        **Step 3 — Inject memory into the planner prompt:**

        ```python
        def plan(diagnosis: dict, drift_report: DriftReport) -> dict:
            current_config = load_config()

            # Load relevant historical context
            drift_type = diagnosis.get("drift_type", "unknown")
            history    = load_relevant_history(drift_type, n_recent=5)
            memory_str = format_memory_for_prompt(history)

            user_message = (
                f"DIAGNOSIS:\n{json.dumps(diagnosis, indent=2)}\n\n"
                f"DRIFT REPORT SUMMARY:\n{drift_report.to_agent_prompt()}\n\n"
                f"CURRENT TRAIN CONFIG:\n{json.dumps(current_config, indent=2)}\n\n"
                f"{memory_str}"   # ← historical context injected here
            )

            raw = _call_llm(PLANNER_SYSTEM, user_message, max_tokens=1000)
        ```

        Now the planner knows what has worked before. If strategy 2 (21-day recency) has succeeded 3 times in a row for covariate drift, the agent learns to anchor its recommendation there rather than exploring randomly.

        ---

        ## The difference this makes to the agent's reasoning

        **Without memory (current):**
        ```
        Planner receives: diagnosis of covariate drift
        Planner reasons: "medium severity covariate drift → 
                        I'll try 30-day, 21-day, 14-day windows"
        ```

        **With memory:**
        ```
        Planner receives: diagnosis of covariate drift + historical context:
                        "21-day recency worked 3/3 times for covariate drift.
                        14-day window failed twice (overfitting to heatwave)."
        Planner reasons: "strong prior that 21-day recency works here →
                        strategy 2 = 21-day recency (high confidence anchor)
                        strategy 1 = 30-day (conservative variant)
                        strategy 3 = 21-day with higher lambda (aggressive variant)"
        ```

        The agent stops re-learning the same lesson every run and starts accumulating genuine operational knowledge about this specific system.

        ---

        ## Why this is episodic memory, not semantic memory

        What you're describing is **episodic memory** — memory of specific past events ("last time this happened, we did X and it worked"). This is the most natural and powerful form of agent memory for your use case.

        It's distinct from semantic memory (general facts about the world) which the LLM already has from training, and procedural memory (how to do things) which is in the system prompts.

        The briefing JSON files already store everything needed for episodic memory. Adding memory is fundamentally a retrieval and injection problem — find the relevant past episodes, format them, inject them into the prompt. The implementation above is roughly 50 lines of code for a significant capability upgrade.

        ---

        ## For your minimal rebuild

        Implement the stateless version first — get the full loop working correctly. Then add memory as a Phase 2 upgrade alongside RAG. At that point your agent narrative becomes:

        *"The agent maintains episodic memory of past drift events. When a new drift event occurs, it retrieves similar historical episodes and uses them to anchor its experiment design — rather than rediscovering optimal strategies from scratch each time."*

        That's a genuinely sophisticated capability and an easy addition once the base system works.
    