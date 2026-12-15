"""
Backtest the trained models race-by-race across the holdout season and
compare them on the metric that matters on race day: "did it put the right
3 drivers in its top 3 for THIS race?"

Three scorers are compared on identical races:
  - classifier : LightGBM binary classifier, ranked by podium probability
  - ranker     : LightGBM lambdarank model, ranked by its per-race score
  - grid       : naive baseline, "the top 3 on the starting grid finish on the podium"

The grid baseline is the bar to beat. In F1 the grid is a very strong predictor;
a model that can't beat it isn't adding anything.

Usage:
    python -m src.models.evaluate
"""
import json
import logging

import joblib
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.models.metrics import exact_podium_rate, podium_hits_per_race, top3_hit_rate
from src.models.train import CATEGORICAL_COLS, NUMERIC_COLS
from src.utils.config import (
    FEATURES_FILE,
    HOLDOUT_SEASON,
    MODEL_FILE,
    RANKER_FILE,
    REFERENCE_META_FILE,
    TARGET_COL,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# display name -> score column ("higher = more likely on the podium")
SCORERS = {
    "classifier": "clf_score",
    "ranker": "rank_score",
    "grid baseline": "grid_score",
}


def score_holdout(test_df: pd.DataFrame, classifier, ranker) -> pd.DataFrame:
    """Add one score column per scorer to the holdout rows."""
    test_df = test_df.copy()
    X = test_df[NUMERIC_COLS + CATEGORICAL_COLS]
    test_df["clf_score"] = classifier.predict_proba(X)[:, 1]
    test_df["rank_score"] = ranker.predict(X)
    test_df["grid_score"] = -test_df["GridPosition"]
    return test_df


def compare_scorers(scored: pd.DataFrame) -> pd.DataFrame:
    """One row per scorer with the headline metrics."""
    rows = []
    for name, col in SCORERS.items():
        hits = podium_hits_per_race(scored, col)["correct_podium_picks"]
        rows.append({
            "scorer": name,
            "top3_hit_rate": top3_hit_rate(scored, col),
            "avg_correct_picks": hits.mean(),
            "all_3_correct": exact_podium_rate(scored, col),
            # ROC-AUC across all rows. For the ranker this pools scores from different
            # races, which aren't strictly comparable, so read it as indicative only.
            "roc_auc": roc_auc_score(scored[TARGET_COL], scored[col]),
        })
    return pd.DataFrame(rows)


def per_race_report(scored: pd.DataFrame) -> pd.DataFrame:
    """Race-by-race correct picks for each scorer, side by side."""
    report = None
    for name, col in SCORERS.items():
        hits = podium_hits_per_race(scored, col)  # same race order for every scorer
        if report is None:
            report = hits[["season", "round", "event_name", "actual_podium"]].copy()
        report[name] = hits["correct_podium_picks"].to_numpy()
    return report


def holdout_leak_reason() -> str | None:
    """
    Why the saved model can't be backtested, if it was trained on the holdout
    season (e.g. by `train --all-data`). Uses the season list train.py writes
    next to the model. Returns None when the backtest is valid.
    """
    if not REFERENCE_META_FILE.exists():
        return None  # older model without metadata: can't tell, allow it
    seasons = json.loads(REFERENCE_META_FILE.read_text()).get("seasons", [])
    if HOLDOUT_SEASON in seasons:
        return (f"The saved model was trained on {HOLDOUT_SEASON} (seasons {seasons}), so a backtest "
                f"on {HOLDOUT_SEASON} would be inflated. Run `python -m src.models.train` "
                f"(without --all-data) to backtest.")
    return None


def backtest() -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """
    Run the holdout backtest. Returns (summary, per_race) or None if there's
    nothing to backtest. Shared by the CLI below and the Streamlit dashboard,
    so both always show the same numbers.
    """
    if not FEATURES_FILE.exists() or not MODEL_FILE.exists():
        logger.warning("Missing %s or %s — run build_features and train first.", FEATURES_FILE, MODEL_FILE)
        return None
    if not RANKER_FILE.exists():
        logger.warning("No ranker at %s — re-run `python -m src.models.train`.", RANKER_FILE)
        return None

    reason = holdout_leak_reason()
    if reason:
        logger.warning(reason)
        return None

    df = pd.read_parquet(FEATURES_FILE)
    for col in CATEGORICAL_COLS:
        df[col] = df[col].astype("category")

    test_df = df[df["season"] == HOLDOUT_SEASON]
    if test_df.empty:
        logger.warning("No rows for holdout season %s — nothing to backtest.", HOLDOUT_SEASON)
        return None

    scored = score_holdout(test_df, joblib.load(MODEL_FILE), joblib.load(RANKER_FILE))
    return compare_scorers(scored), per_race_report(scored)


def run() -> None:
    result = backtest()
    if result is None:
        return
    summary, races = result

    print(f"\n=== Per-race backtest, season {HOLDOUT_SEASON} (correct podium picks out of 3) ===")
    print(races[["round", "event_name", "actual_podium", "classifier", "ranker", "grid baseline"]]
          .to_string(index=False))
    print(f"\n=== Model comparison over {len(races)} races ===")
    print(summary.to_string(index=False, float_format="%.3f"))

    best = summary.loc[summary["top3_hit_rate"].idxmax(), "scorer"]
    grid = summary.set_index("scorer").loc["grid baseline", "top3_hit_rate"]
    for name in ("classifier", "ranker"):
        delta = summary.set_index("scorer").loc[name, "top3_hit_rate"] - grid
        print(f"{name:>10} vs grid baseline: {delta:+.3f} top-3 hit rate")
    print(f"Best on top-3 hit rate: {best}")


if __name__ == "__main__":
    run()
