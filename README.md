# Energy Drift Agent

An autonomous MLOps agent that monitors a deployed electricity demand forecasting model for data drift, diagnoses what kind of drift occurred, runs remediation experiments, and presents a briefing for human approval before anything reaches production.

The forecasting target is hourly electricity demand for the Netherlands. The model is deliberately simple (a tree-based regressor). The focus of the project is the monitoring and agent loop around it.

> **Status:** working command-line prototype. The dashboard (Streamlit) and prediction API (FastAPI) are not built yet. The the system runs on **live** data when API is provided. Else it runs on synthetic data we generate that emulates quite closely to real data. See [Known limitations](#known-limitations).

---

## What problem this addresses

A model trained on historical data degrades when the world changes, and a drift alert alone doesn't say what to do. A heatwave, a rise in heat pump adoption, an industrial shutdown and a broken temperature sensor can all produce "features drifted" and "error went up", but they call for different responses:

| Situation | Sensible response |
|---|---|
| Inputs moved into a range the model hasn't seen (heatwave) | Retrain with a window and weighting that include the new range |
| The input-to-demand relationship changed (heat pumps) | Retrain mostly on recent data |
| Overall demand level shifted (industrial shutdown) | Retrain with the new level represented, keep history |
| Sensor or pipeline fault | **Do not retrain.** Escalate to a human |

The agent's job is to tell these apart from the available evidence, then choose and test a remedy. In real-world deployed machine learning system, drifts usually require on-call ML engineers who monitors model performances and handle drift alers. However, some drifts have insignificant effects on performance and some have strong significance - knowing this before hand requires industrial domain expertise. The proposition here is that LLM agents are trained on enough knowledge materials to contain domain expertise on both ML engineering (model training, drift detection methods) and industrial domain expertise for which these models are build.

## How it works

```mermaid
flowchart TD
    A[Demand + weather data] --> B[Feature engineering]
    B --> C[Baseline model + holdout set]
    B --> D[Drift detection]
    D -->|no drift| Z[Log and stop]
    D -->|drift| E[1. Diagnose: LLM + tools]
    E -->|data quality| H[Escalate to human, no retraining]
    E --> F[2. Plan 3 experiments: LLM]
    F --> G[3. Execute: retrain + evaluate, no LLM]
    G --> I[4. Reflect: LLM writes briefing]
    I --> J{Human approval}
    J -->|approve| K[Deploy model, advance holdout]
    J -->|reject| L[Keep current model]
```

1. **Detect.** Per-feature Kolmogorov-Smirnov tests compare a reference window with the current window (via [Evidently](https://github.com/evidentlyai/evidently), with a scipy fallback). A separate physical-bounds check catches impossible values, such as a 90°C temperature, before any statistical test runs.
2. **Diagnose (LLM).** The agent reads the drift report, decides which diagnostic tools to call (weather context, feature importances, performance history), and classifies the drift as covariate, concept, label, data quality or none, with a severity and a confidence score.
3. **Plan (LLM).** The agent proposes three experiments, each a set of changes to `train_config.json`: a conservative variant, a recommended one, and an aggressive one.
4. **Execute (code only).** Each experiment retrains the model and evaluates it on the holdout set. No LLM is involved, because execution is deterministic.
5. **Reflect (LLM).** The agent compares the results and writes a briefing: what was tried, which strategy won, why, and what the caveats are.
6. **Approve (human).** Nothing is deployed until a person approves.

### Design decisions

- **The agent edits one config file, not code.** Every change is a small, readable diff that can be reviewed and reverted. Changes are intended to be committed to git as an audit trail.
- **Hard stops.** Data quality drift never triggers retraining. Low confidence combined with low severity escalates to a human instead of acting.
- **Rolling holdout.** The holdout window is fixed at setup and advances only when a new model is approved, so candidate models are always compared on the same data.
- **Fallbacks for LLM failures.** If a response can't be parsed, rule-based fallbacks run, and the fallback briefing reports reduced confidence instead of claiming certainty.

## Drift simulation

Real drift is rare, so the project injects controlled drift into the current window to exercise the agent:

| `--drift` | What is simulated | Intended agent response |
|---|---|---|
| `covariate` | Temperature shift (heatwave) with consistent demand change | Retrain with recent data and recency weighting |
| `concept` | Demand responds more steeply to temperature (heat pumps) | Shorter window, strong recency weighting |
| `label` | Overall demand level drops | Rebalance and retrain |
| `data_quality` | Corrupted temperature readings | Refuse to retrain, escalate |

"Intended" means design intent. Diagnosis accuracy across these cases has not been formally measured yet.

## Project structure

```
src/
├── main.py                  CLI entry point (setup, simulate)
├── utils.py                 shared helpers (LLM call, JSON serialisation)
├── agent/
│   ├── tools.py             tools the agent can call
│   ├── diagnoser.py         step 1: classify the drift
│   ├── planner.py           step 2: design three experiments
│   ├── executor.py          step 3: run experiments
│   ├── reflector.py         step 4: write the briefing
│   └── loop.py              orchestrates the four steps
├── data/
│   ├── entsoe_fetcher.py    demand data (ENTSO-E or synthetic)
│   ├── weather_fetcher.py   weather data (Open-Meteo or synthetic)
│   └── feature_engineer.py  features and drift injection
├── model/
│   └── trainer.py           config-driven training and evaluation
└── monitoring/
    └── drift_detector.py    drift detection and report
train_config.json            the one file the agent edits
```

## Getting started

Requires Python 3.9+ and an [Anthropic API key](https://console.anthropic.com).

```bash
git clone <your-repo-url>
cd <repo>
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # then add your ANTHROPIC_API_KEY
cd src
python3 main.py setup                       # build data, train baseline, save holdout
python3 main.py simulate --drift covariate  # inject drift and run the agent loop
```

Run `simulate` with each of the four drift types. Outputs (drift reports, briefings, experiment results) are written to disk under the project directory. Check the paths printed in the terminal.

### Configuration

| Variable | Required | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | Yes | LLM calls for diagnose, plan and reflect |
| `ENTSOE_API_KEY` | No | Real ENTSO-E demand data. Without it, synthetic demand is used |

Weather comes from [Open-Meteo](https://open-meteo.com) and needs no key. Never commit `.env`.

## Example output

> **TODO:** 

## Known limitations

These are real and worth knowing before reading any result:

- **Synthetic data by default if no API keys provided.** Without an ENTSO-E key, demand is generated, and the generator's temperature-demand relationship is simplistic. Findings on synthetic data say little about real grids.
- **Diagnosis accuracy is unmeasured.** The evidence available to the agent distinguishes covariate and data quality drift reasonably well. Concept versus label drift is harder, because both mainly shift the demand-derived features. Planned: a table of injected versus diagnosed type over repeated runs.
- **Weather cross-check in simulation.** The weather tool reflects the real world, while injected drift lives only in the simulated current window, so the tool can contradict the scenario. It needs to be made scenario-aware.
- **Drift thresholds are heuristics.** The dataset-level drift decision is a share-of-features threshold and does not weight by feature importance. Calendar features that cannot drift dilute the share.
- **Evaluation uses a historical holdout.** Candidate models are compared on held-out data that does not contain the injected drift, so the comparison measures retained forecasting ability more than adaptation to the new regime.
- **Real-data latency is not modelled.** ENTSO-E must publish actual load within one hour of the operating period under Regulation (EU) 543/2013, but the synthetic generator has no such lag, and real data may arrive at sub-hourly resolution.
- **No automated tests yet.**

## Roadmap

- Unit tests for data, model, drift detection and agent output structure
- Richer diagnostic evidence: signed residuals sliced by temperature and hour, target distribution tests, data integrity profile, historical drift reports
- Streamlit dashboard with an approve/reject interface
- FastAPI prediction endpoint
- Episodic memory of past drift events and outcomes
- Native function calling for structured outputs; LangGraph orchestration
- Real ENTSO-E data validation

## Tech stack

Python, pandas, NumPy, scikit-learn, SciPy, Evidently, Anthropic Claude API, Open-Meteo, ENTSO-E Transparency Platform (via `entsoe-py`), Parquet (pyarrow), python-dotenv.

## License

> **TODO:** 

## Acknowledgements

Drift-detection background from Chip Huyen, *Designing Machine Learning Systems*.
