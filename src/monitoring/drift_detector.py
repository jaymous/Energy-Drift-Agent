"""
drift_detector.py
Wrap evidently AI to produce a structured drift report.
Falls back to scipy KS test if Evidently is not installed.

The DriftReport.to_agent_prompt() method converts statistics into a readable string
the LLM agent can reason about
"""

import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from utils import holidays_between_dates, pd_datetime

REPORTS_PATH = Path("monitoring/reports")


@dataclass
class FeatureDrift:
    name: str
    drifted: bool
    p_value: float
    stat_test: str
    ref_mean: float
    cur_mean: float
    mean_shift: float
    ref_std: float
    cur_std: float
    importance: float = 0.0  # filled in from model feature importances


@dataclass
class DriftReport:
    timestamp: str
    dataset_drifted: bool
    drift_share: float
    n_drifted: int
    n_total: int
    features: list[FeatureDrift]
    label_shift: Optional[float] = None
    baseline_mae: Optional[float] = None
    current_mae: Optional[float] = None
    perf_degradation: Optional[float] = None

    def drifted_features(self) -> list[FeatureDrift]:
        """
        list of drifted features.
        """
        return [f for f in self.features if f.drifted]

    def to_agent_prompt(self) -> str:
        """
        Compact readable summary for the LLM agent.
        """
        lines = [
            # in _ks_fallback function below, if >0.2 of the features drift, the dataset is considered drifted
            # in _evidently function, we set the drift_share_threshold = 0.15 , > 0.15 of features drift = dataset drifted
            f"Drift detected: {self.dataset_drifted}",
            f" Drifted features: {self.n_drifted}/{self.n_total} ({self.drift_share:.0%})",
        ]
        if self.baseline_mae and self.current_mae:
            lines.append(
                f"Model performance: baseline MAE={self.baseline_mae:.1f} MW, "
                f"current MAE={self.current_mae:.1f} MW "
                f"(degradation={self.perf_degradation:.1f}%)"
            )
        for f in self.features:
            if f.drifted:
                imp = f" [importance={f.importance:.3f}]" if f.importance > 0 else ""
                lines.append(
                    f" - {f.name}: {f.ref_mean:.2f} → {f.cur_mean:.2f}"  # don't we need to tell the LLM agent that this is ref_mean and cur_mean respectively?
                    f"(Δ={f.mean_shift:+.2f}, p={f.p_value:.4f}){imp}"
                )
        if self.label_shift is not None:
            lines.append(f"Target (demand) shift magnitude: {self.label_shift:.1f} MW")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "dataset_drifted": self.dataset_drifted,
            "drift_share": self.drift_share,
            "n_drifted": self.n_drifted,
            "n_total": self.n_total,
            "features": [{k: v for k, v in f.__dict__.items()} for f in self.features],
            "label_shift": self.label_shift,
            "baseline_mae": self.baseline_mae,
            "current_mae": self.current_mae,
            "perf_degradation": self.perf_degradation,
        }

    def save(self):
        import os
        import tempfile

        from utils import NumpyEncoder

        REPORTS_PATH.mkdir(parents=True, exist_ok=True)
        safe_ts = self.timestamp[:19].replace(":", "-")
        final_path = (
            REPORTS_PATH / f"report_{safe_ts}.json"
        )  # file name usually should not contain : but "-" is acceptable

        tmp_fd, tmp_path = tempfile.mkstemp(
            dir=REPORTS_PATH, prefix="tmp_report_", suffix=".json"
        )
        try:
            # if anything happens during json.dump, the temporary file is corrupted but not the one
            # at the final_path which may be an existing file
            with os.fdopen(tmp_fd, "w") as f:
                json.dump(self.to_dict(), f, indent=2, cls=NumpyEncoder)
            # if no error occurs, during dump, we can take the path name at final_path
            # and replace the tmp_path current path name. this overwrites the object at final_path
            # and there is only one object (we don't need to manually remove the tmp_path)
            os.replace(tmp_path, final_path)
            print(f"[drift] Report saved to {final_path}")
        except Exception as e:
            # if an error occurs during the above try block we remove the temporary file object to save space
            # and avoid accumulation of corrupted and useless files
            os.unlink(tmp_path)

            # continue to raise the error after deleting temporary file to alert user
            raise e

        return final_path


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
        if pct_impossible > 0.05:  # more than 5% of readings impossible
            quality_issues.append(
                f"temperature_c: {pct_impossible:.1%} of values outside "
                f"physical range (-40°C to 60°C)"
            )

    # Check demand for physically impossible values
    if "demand_lag_1h" in cur.columns:
        impossible_demand = cur["demand_lag_1h"] < 0
        if impossible_demand.any():
            quality_issues.append("demand values contain negatives — impossible")

    if quality_issues:
        # Return a data quality report immediately without running KS tests
        return _make_data_quality_report(quality_issues, timestamp)

    return None  # No data quality issues — proceed with normal drift detection


def _make_data_quality_report(
    quality_issues: list,
    timestamp: str,
    feature_cols: Optional[list] = None,
    ref: Optional[pd.DataFrame] = None,
    cur: Optional[pd.DataFrame] = None,
) -> DriftReport:
    """
    Creates a DriftReport specifically for data quality issues.

    Called when physically impossible values are detected BEFORE running
    KS tests. This bypasses the normal statistical drift detection path
    and creates a report that signals to the agent:
      - dataset_drifted = True  (something is wrong)
      - drift_share is small    (few features affected, but severity is extreme)
      - features list describes which columns have quality issues
      - The agent reads this and diagnoses "data_quality" drift type

    WHY A SEPARATE FUNCTION?
    Normal KS-based drift detection might MISS data quality issues if
    only 1-2 features have impossible values (below the share threshold).
    This function ensures data quality issues always produce a report
    regardless of how many features are affected.

    Args:
        quality_issues: List of human-readable strings describing each issue.
                        e.g. ["temperature_c: 15% of values above 60°C"]
        timestamp:      ISO format timestamp string for the report
        feature_cols:   Optional list of feature column names (for n_total)
        ref:            Optional reference DataFrame (for computing ref statistics)
        cur:            Optional current DataFrame (for computing cur statistics)

    Returns:
        DriftReport with dataset_drifted=True and features describing
        the quality issues found.
    """
    features = []

    for issue_description in quality_issues:
        # Parse which feature is affected from the issue description string
        # Convention: issue strings start with "feature_name: description"
        # e.g. "temperature_c: 15% of values outside physical range"
        feature_name = issue_description.split(":")[0].strip()

        # Compute basic statistics if data is available
        # These help the agent understand the magnitude of the issue
        # more extreme values will shift the mean more, and if there are
        # lots of values deviating from mean, could signal a lot extreme values
        # allow agent to ascertain the severity of data quality drift
        ref_mean = 0.0
        cur_mean = 0.0
        ref_std = 0.0
        cur_std = 0.0

        if (
            ref is not None
            and cur is not None
            and (feature_name in ref.columns and feature_name in cur.columns)
        ):
            ref_mean = round(float(ref[feature_name].mean()), 4)
            cur_mean = round(float(cur[feature_name].mean()), 4)
            ref_std = round(float(ref[feature_name].std()), 4)
            cur_std = round(float(cur[feature_name].std()), 4)

        # Create a FeatureDrift for this quality issue
        # We use extreme sentinel values for p_value to signal this is
        # not a statistical test result but a physical impossibility check
        features.append(
            FeatureDrift(
                name=feature_name,
                drifted=True,  # always True — quality issue IS drift
                p_value=0.0,  # sentinel: 0.0 = physically impossible,
                # not just statistically significant
                stat_test="physical_bounds_check",  # distinguishes from KS test
                # agent reads this and knows
                # it's a quality issue
                ref_mean=ref_mean,
                cur_mean=cur_mean,
                mean_shift=round(cur_mean - ref_mean, 4),
                ref_std=ref_std,
                cur_std=cur_std,
                importance=0.0,  # filled in later by detect_drift()
                # if feature importances are available
            )
        )

    # Calculate drift share based on affected features
    # Note: this will be small (e.g. 1-3 features out of 22)
    # but dataset_drifted is set to True regardless of share
    # because physical impossibilities are always serious
    n_total = len(feature_cols) if feature_cols else len(features)
    n_drifted = len(features)
    drift_share = round(n_drifted / n_total, 4) if n_total > 0 else 0.0

    return DriftReport(
        timestamp=timestamp,
        dataset_drifted=True,  # ALWAYS True for data quality issues
        # regardless of how many features are affected
        # one physically impossible feature is enough
        drift_share=drift_share,  # will be small — that's expected and correct
        # the agent uses stat_test="physical_bounds_check"
        # to identify this as quality drift, not the share
        n_drifted=n_drifted,
        n_total=n_total,
        features=features,
        label_shift=None,  # not meaningful for data quality issues
    )


def detect_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    feature_cols: list[str],
    holidays: set,
    ref_target: Optional[pd.Series] = None,
    cur_target: Optional[pd.Series] = None,
    feature_importances: Optional[dict] = None,
    drift_threshold: Optional[float] = 0.05,
    baseline_mae: Optional[float] = None,
    current_mae: Optional[float] = None,
) -> DriftReport:
    """
    Runs drift detection on feature columns.
    Use Evidently if installed, scipy KS test otherwise.
    """
    from datetime import datetime

    timestamp = datetime.now().isoformat()

    # Data Quality drift detection: before checking for other drifts, check for data quality drift first
    # If it exist, we create report to escalate to user first - user needs to fix data quality issue
    # if other drift exist at the same time, the detection and model training comes after data quality remediation
    # data quality fix takes precedence!
    quality_report = _check_data_quality(reference, current, feature_cols, timestamp)
    if quality_report is not None:
        return quality_report

    try:
        report = _evidently(
            reference,
            current,
            feature_cols,
            ref_target,
            cur_target,
            drift_threshold,
            timestamp,
            holidays=holidays,
        )
    except ImportError:
        report = _ks_fallback(
            reference,
            current,
            feature_cols,
            ref_target,
            cur_target,
            drift_threshold,
            timestamp,
        )

    # attach feature importances if available
    if feature_importances:
        for feat in report.features:
            # there are a few situations in which evidently contains some features
            # that are not in feature_importances - note that feature_importances come from
            # the current trained model that we are evalulating:
            # 1. features_to_drop during the baseline training phase could contain
            # some features. If Evidently was passed in the full dataframe, which is possible,
            # then it contains these dropped features becuase the fulll_df was given to detect_drift func
            # 2. evidently looks at the target_variable "demand_dw" just like any other features, mainly
            # because we are monitoring label distribution shift as well. but this is not part of "feature_importances"
            # tracked during training because the target variable is not a feature
            # 3. there could be mismatch in features when the newer data contain new features that are not in the
            # older model
            # we assign 0.0 to the feature's importance if it doesn't exist in the training data

            feat.importance = feature_importances.get(feat.name, 0.0)

    # Attach performance metrics
    if baseline_mae is not None:
        report.baseline_mae = baseline_mae
    if current_mae is not None:
        report.current_mae = current_mae
        if baseline_mae:
            report.perf_degradation = round(
                (current_mae - baseline_mae) / baseline_mae * 100, 2
            )

    return report


def _ks_fallback(
    ref, cur, feature_cols, ref_target, cur_target, threshold, timestamp
) -> DriftReport:
    from scipy.stats import ks_2samp

    features = []
    for col in feature_cols:
        if col not in ref.columns or col not in cur.columns:
            continue
        _, p = ks_2samp(ref[col].dropna(), cur[col].dropna())
        features.append(
            FeatureDrift(
                name=col,
                drifted=(p < threshold),
                p_value=round(p, 4),
                stat_test="ks_2samp",
                ref_mean=round(float(ref[col].mean()), 4),
                cur_mean=round(float(cur[col].mean()), 4),
                mean_shift=round(float(cur[col].mean() - ref[col].mean()), 4),
                ref_std=round(float(ref[col].std()), 4),
                cur_std=round(float(cur[col].std()), 4),
            )
        )

    n_drifted = sum(1 for f in features if f.drifted)
    drift_share = n_drifted / len(features) if features else 0

    label_shift = None
    if ref_target is not None and cur_target is not None:
        label_shift = round(float(cur_target.mean() - ref_target.mean()), 2)

    return DriftReport(
        timestamp=timestamp,
        dataset_drifted=(drift_share > 0.2),
        drift_share=round(drift_share, 4),
        n_drifted=n_drifted,
        n_total=len(features),
        features=features,
        label_shift=label_shift,
    )


def _evidently(
    ref,
    cur,
    feature_cols,
    ref_target,
    cur_target,
    threshold,
    timestamp,
    holidays,
) -> DriftReport:
    # note that there are newer versions of evidently with different APIs, this was initially using 0.7.2 but has since been downgraded to 0.6.6 due to compatibility issues with how the
    # current code was written. In the future, we can upgrade to newer versions of of evidently,
    from evidently import ColumnMapping
    from evidently.metric_preset import DataDriftPreset
    from evidently.report import Report

    # amke a copy because we are gonna insert the target column
    ref_df = ref[feature_cols].copy()
    cur_df = cur[feature_cols].copy()

    if ref_target is not None:
        ref_df["demand_dw"] = ref_target.values
        cur_df["demand_dw"] = cur_target.values
        col_map = ColumnMapping(target="demand_dw")
    else:
        col_map = ColumnMapping()

    report = Report(
        # 15% is used because when drift occurs (from inject_drift), more than 15% of features would have distribution shift
        # while if it is data quality issue, only 13.6% of features would have distribution shift
        # data quality shift is handled differently from the other types of drift, please refer to detect_drift function for more info!
        metrics=[DataDriftPreset(drift_share=0.15)]
    )  # report setting uses the DataDriftPreset

    # Run report using evidently, but catch warnings and print them to console. This is because evidently may throw warnings when holidays are not present in the current data range, which is expected if the current data range is too short to include holidays. We want to inform the user of this, but not fail the drift detection process.
    with warnings.catch_warnings(record=True) as captured:
        warnings.filterwarnings(
            "error",
            category=RuntimeWarning
        )
        report.run(
                reference_data=ref_df, current_data=cur_df, column_mapping=col_map # main run
            )  # column map tells evidently which one is the target
    if captured:
        for warning in captured:
            print(f"[drift] Evidently warning: {warning.message}")

        hol_dates_in_ref_range = 0
        hol_dates_in_cur_range = 0
        for date in holidays:
            if pd_datetime(date) >= ref.index.min().dt.strftime("%Y-%m-%d") and pd_datetime(date) <= ref.index.max().dt.strftime("%Y-%m-%d"):
                hol_dates_in_ref_range += 1
            if pd_datetime(date) >= cur.index.min().dt.strftime("%Y-%m-%d") and pd_datetime(date) <= cur.index.max().dt.strftime("%Y-%m-%d"):
                hol_dates_in_cur_range += 1

        if hol_dates_in_ref_range > 0 and hol_dates_in_cur_range == 0:
            print(f"""[drift] Warning: Holidays detected in reference data but not in current data. This is okay.
                  current data may be missing holidays due to the date range being too short ({len(cur_df)} days) such that holidays are not within the current data range. Please check the current data range and ensure it includes holidays if applicable.""")

        if hol_dates_in_ref_range == 0:

            raise ValueError("""[drift] Warning: Holidays NOT detected in reference data. This is NOT okay. Please check that the reference data range contains holidays. If not, ensure reference date range is long enough to include holidays.""")
    
    result = report.as_dict()

    drift_data = result["metrics"][0]["result"]
    features = []
    for col, data in drift_data.get("drift_by_columns", {}).items():
        if col == "demand_mw":
            continue
        if col not in ref.columns:
            continue
        features.append(
            FeatureDrift(
                name=col,
                drifted=data.get("drift_detected", False),
                p_value=round(data.get("p_value", 1.0), 4),
                stat_test=data.get("stattest_name", "unknown"),
                ref_mean=round(float(ref[col].mean(), 4)),
                cur_mean=round(float(cur[col].mean()), 4),
                mean_shift=round(float(cur[col].mean() - ref[col].mean()), 4),
                ref_std=round(float(ref[col].std()), 4),
                cur_std=round(float(cur[col].std()), 4),
            )
        )

    n_drifted = sum(1 for f in features if f.drifted)
    drift_share = n_drifted / len(features) if features else 0
    label_shift = None
    if ref_target is not None and cur_target is not None:
        label_shift = round(float(cur_target.mean() - ref_target.mean()), 2)

    return DriftReport(
        timestamp=timestamp,
        dataset_drifted=drift_data.get("dataset_drift", False),
        drift_share=round(drift_share, 4),
        n_drifted=n_drifted,
        n_total=len(features),
        features=features,
        label_shift=label_shift,
    )


def load_latest_report() -> Optional[DriftReport]:
    if not REPORTS_PATH.exists():
        return None

    # Skip temp files (files starting with tmp_) - these are mid-write
    # glob method creates a generator object containing file paths with the stated pattern "report_*.json"
    # it can be iterated over to create the list object containing the file path objects shown below
    reports = sorted([p for p in REPORTS_PATH.glob("report_*.json")], reverse=True)
    if not reports:
        return None
    for report_path in reports:
        try:
            with open(report_path) as f:
                data = json.load(f)
            features = [FeatureDrift(**fd) for fd in data.get("features", [])]
            data_without_features = {k: v for k, v in data.items() if k != "features"}
            return DriftReport(
                features=features, **data_without_features
            )  # only the latest report will be returned due to sorting
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            print(f"[drift] Skipping corrupted report {report_path.name}")
            continue

    return None

