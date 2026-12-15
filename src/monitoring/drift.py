"""
Prediction drift monitoring.

Question this answers: "Does the model's output for THIS race look like the
outputs it produced on the data it was trained on?" If not, something upstream
has changed — a new regulation era, a team suddenly much faster, a broken
feature (e.g. a column that silently became all-NaN) — and the probabilities
shouldn't be trusted blindly.

How it works:
  1. At training time, train.py saves the model's predicted podium
     probabilities on the training set (the *reference* distribution).
  2. For each new race, we compare that race's predicted probabilities
     (~20 values, one per driver) against the reference with:
       - PSI (Population Stability Index): binned comparison of the two
         distributions. Industry rule of thumb: < 0.1 stable,
         0.1-0.25 moderate shift, > 0.25 significant shift.
       - Two-sample Kolmogorov-Smirnov test: max gap between the two CDFs,
         with a p-value.
  3. Each race's drift report is logged as its own MLflow run in the
     "f1-podium-drift" experiment, tagged with the training run it was
     compared against, so drift can be charted race over race in the MLflow UI.

Caveats worth knowing (and saying in an interview):
  - ~20 predictions per race is a small sample, so PSI uses few bins
    (quintiles by default) and a single race's PSI is noisy. Look at the
    trend across races rather than one value.
  - The reference is in-sample (training-set) predictions, which tend to be
    a bit more confident than predictions on unseen data. A little drift on
    every race is expected; a jump is what matters.
  - This monitors *prediction* drift. It needs no race results, so it runs
    before the race. Checking accuracy needs the results, and that is what
    evaluate.py does.

Usage (backfill: replay every race in the holdout season and log drift):
    python -m src.monitoring.drift
"""
import json
import logging

import mlflow
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.utils.config import (
    FEATURES_FILE,
    HOLDOUT_SEASON,
    MODEL_FILE,
    REFERENCE_PREDICTIONS_FILE,
    REFERENCE_META_FILE,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DRIFT_EXPERIMENT = "f1-podium-drift"
PSI_BINS = 5
PSI_MODERATE = 0.1
PSI_SIGNIFICANT = 0.25
_EPS = 1e-4  # keeps PSI finite when a bin is empty in one distribution


def psi(reference: np.ndarray, current: np.ndarray, n_bins: int = PSI_BINS) -> float:
    """
    Population Stability Index of `current` relative to `reference`.

    Bin edges are quantiles of the reference, so each bin holds ~equal
    reference mass. The outer edges are opened to +/-inf so values outside
    the reference range still land in a bin.
    """
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    if reference.size == 0 or current.size == 0:
        raise ValueError("psi() needs non-empty reference and current arrays")

    edges = np.unique(np.quantile(reference, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf

    ref_frac = np.histogram(reference, bins=edges)[0] / reference.size
    cur_frac = np.histogram(current, bins=edges)[0] / current.size
    ref_frac = np.clip(ref_frac, _EPS, None)
    cur_frac = np.clip(cur_frac, _EPS, None)
    return float(np.sum((cur_frac - ref_frac) * np.log(cur_frac / ref_frac)))


def drift_status(psi_value: float) -> str:
    if psi_value < PSI_MODERATE:
        return "stable"
    if psi_value < PSI_SIGNIFICANT:
        return "moderate"
    return "significant"


def compute_drift_report(reference: np.ndarray, current: np.ndarray) -> dict:
    """All drift statistics for one race's predictions vs. the reference."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    psi_value = psi(reference, current)
    ks = ks_2samp(reference, current)
    return {
        "psi": psi_value,
        "ks_statistic": float(ks.statistic),
        "ks_pvalue": float(ks.pvalue),
        "mean_proba": float(current.mean()),
        "reference_mean_proba": float(reference.mean()),
        "mean_shift": float(current.mean() - reference.mean()),
        "max_proba": float(current.max()),
        # A calibrated model's probabilities should sum to ~3 per race
        # (three podium places). Large deviations are a useful sanity signal.
        "sum_proba": float(current.sum()),
        "n_drivers": int(current.size),
        "status": drift_status(psi_value),
    }


def load_reference() -> tuple[np.ndarray, dict]:
    if not REFERENCE_PREDICTIONS_FILE.exists():
        raise FileNotFoundError(
            f"No reference predictions at {REFERENCE_PREDICTIONS_FILE}. "
            "Run `python -m src.models.train` first."
        )
    reference = np.load(REFERENCE_PREDICTIONS_FILE)
    meta = json.loads(REFERENCE_META_FILE.read_text()) if REFERENCE_META_FILE.exists() else {}
    return reference, meta


def log_race_drift(
    current: np.ndarray,
    season: int,
    round_number: int,
    event_name: str,
    reference: np.ndarray | None = None,
    reference_meta: dict | None = None,
) -> dict:
    """Compute drift for one race and log it as an MLflow run. Returns the report."""
    if reference is None:
        reference, reference_meta = load_reference()
    reference_meta = reference_meta or {}

    report = compute_drift_report(reference, current)

    mlflow.set_experiment(DRIFT_EXPERIMENT)
    with mlflow.start_run(run_name=f"{season}-R{round_number:02d} {event_name}"):
        mlflow.set_tags({
            "season": season,
            "round": round_number,
            "event_name": event_name,
            "drift_status": report["status"],
            "training_run_id": reference_meta.get("training_run_id", "unknown"),
        })
        mlflow.log_metrics({k: v for k, v in report.items() if k != "status"},
                           step=season * 100 + round_number)

    log = logger.warning if report["status"] == "significant" else logger.info
    log("Drift %s R%s %s: PSI=%.3f (%s), KS=%.3f p=%.3f, sum(proba)=%.2f",
        season, round_number, event_name, report["psi"], report["status"],
        report["ks_statistic"], report["ks_pvalue"], report["sum_proba"])
    return report


def backfill_holdout() -> pd.DataFrame:
    """Replay every race in the holdout season as if it were live, logging drift per race."""
    import joblib
    from src.models.train import CATEGORICAL_COLS, NUMERIC_COLS

    reference, meta = load_reference()
    model = joblib.load(MODEL_FILE)

    df = pd.read_parquet(FEATURES_FILE)
    for col in CATEGORICAL_COLS:
        df[col] = df[col].astype("category")
    holdout = df[df["season"] == HOLDOUT_SEASON]
    if holdout.empty:
        logger.warning("No rows for holdout season %s; nothing to backfill.", HOLDOUT_SEASON)
        return pd.DataFrame()

    rows = []
    for (season, round_), race in holdout.groupby(["season", "round"]):
        proba = model.predict_proba(race[NUMERIC_COLS + CATEGORICAL_COLS])[:, 1]
        report = log_race_drift(proba, int(season), int(round_), race["event_name"].iloc[0],
                                reference=reference, reference_meta=meta)
        rows.append({"season": season, "round": round_,
                     "event_name": race["event_name"].iloc[0], **report})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    summary = backfill_holdout()
    if not summary.empty:
        cols = ["round", "event_name", "psi", "status", "ks_statistic", "ks_pvalue", "sum_proba"]
        print("\n=== Prediction drift vs. training distribution ===")
        print(summary[cols].to_string(index=False, float_format="%.3f"))
        print("\nstatus counts:", summary["status"].value_counts().to_dict())
