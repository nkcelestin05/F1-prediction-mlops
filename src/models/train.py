"""
Train a baseline podium-probability classifier and log the run to MLflow.

Baseline: LightGBM binary classifier (gradient-boosted trees handle the
mixed numeric/categorical, non-linear nature of race data well and are
a reasonable default before reaching for a learning-to-rank model).

Usage:
    python -m src.models.train
    mlflow ui   # to inspect runs at http://localhost:5000
"""
import json
import logging

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
)
from sklearn.model_selection import train_test_split

from src.models.metrics import top3_hit_rate

from src.utils.config import (
    FEATURES_FILE,
    MODEL_FILE,
    RANKER_FILE,
    REFERENCE_META_FILE,
    REFERENCE_PREDICTIONS_FILE,
    TARGET_COL,
    HOLDOUT_SEASON,
    RANDOM_SEED,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CATEGORICAL_COLS = ["TeamName", "event_name"]
NUMERIC_COLS = [
    "GridPosition", "quali_position", "grid_vs_quali_delta",
    "driver_avg_finish_last_n", "driver_avg_points_last_n", "driver_podiums_last_n",
    "team_avg_points_last_n", "driver_track_avg_finish", "season_points_before_race",
    "air_temp", "track_temp", "rainfall",
]


def load_features() -> pd.DataFrame:
    df = pd.read_parquet(FEATURES_FILE)
    for col in CATEGORICAL_COLS:
        df[col] = df[col].astype("category")
    return df


def temporal_train_test_split(df: pd.DataFrame):
    """
    Season-based split, NOT a random split. Predicting the future using a
    randomly shuffled split leaks future-season information into training —
    a classic mistake in time-series-flavored problems like this one.
    """
    # Strictly earlier seasons only: once later seasons are ingested (e.g. 2026
    # with a 2025 holdout), "!=" would train on the future and inflate the backtest.
    train_df = df[df["season"] < HOLDOUT_SEASON]
    test_df = df[df["season"] == HOLDOUT_SEASON]
    if test_df.empty:
        logger.warning(
            "Holdout season %s not found in data; falling back to a random split of whole races.",
            HOLDOUT_SEASON,
        )
        # Split by RACE, not by row: the ranker needs every driver of a race in
        # the same split, and per-race hit rate is meaningless on partial races.
        races = df[["season", "round"]].drop_duplicates()
        train_races, test_races = train_test_split(races, test_size=0.2, random_state=RANDOM_SEED)
        train_df = df.merge(train_races, on=["season", "round"])
        test_df = df.merge(test_races, on=["season", "round"])
    return train_df, test_df


def train_model(train_df: pd.DataFrame, params: dict) -> lgb.LGBMClassifier:
    X_train = train_df[NUMERIC_COLS + CATEGORICAL_COLS]
    y_train = train_df[TARGET_COL]

    model = lgb.LGBMClassifier(**params)
    model.fit(X_train, y_train, categorical_feature=CATEGORICAL_COLS)
    return model


# --- Ranking model ----------------------------------------------------------
# The classifier treats every driver-race row independently and answers
# "how likely is THIS driver to finish top 3?". But a podium is relative: exactly
# three drivers make it, and it depends on who else is in the race. A
# learning-to-rank model (LambdaMART, LightGBM's `lambdarank` objective) is
# trained on whole races at once and directly optimises the ORDER of drivers
# within each race (NDCG@3), which is what the top-3 hit rate measures.
#
# Trade-off: ranker scores are only meaningful relative to other drivers in the
# same race; they are not probabilities. So the classifier stays the model
# behind the API / predict_upcoming / drift monitoring, and the ranker is
# compared against it in evaluate.py.

RANKER_PARAMS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "eval_at": [3],
    "n_estimators": 300,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 15,
    "colsample_bytree": 0.8,
    "random_state": RANDOM_SEED,
}


def make_relevance(finish_position: pd.Series) -> pd.Series:
    """
    Graded relevance label for lambdarank: P1 -> 3, P2 -> 2, P3 -> 1, everyone
    else (including DNF / not classified, which have NaN position) -> 0.
    Only the podium gets credit because the evaluation target is the podium;
    the grading teaches the model that the winner matters more than P3.
    """
    pos = pd.to_numeric(finish_position, errors="coerce")
    return (4 - pos).clip(lower=0).fillna(0).astype(int)


def _sort_by_race(df: pd.DataFrame) -> pd.DataFrame:
    # LightGBM's `group` argument is a list of group sizes, which only works if
    # each race's rows are contiguous; sorting guarantees that.
    return df.sort_values(["season", "round"], kind="stable")


def race_group_sizes(df: pd.DataFrame) -> list[int]:
    """Rows per race, in the order races appear in `df` (must be sorted by race)."""
    return df.groupby(["season", "round"], sort=False, observed=True).size().tolist()


def train_ranker(train_df: pd.DataFrame, params: dict | None = None) -> lgb.LGBMRanker:
    params = params or RANKER_PARAMS
    train_df = _sort_by_race(train_df)
    ranker = lgb.LGBMRanker(**params)
    ranker.fit(
        train_df[NUMERIC_COLS + CATEGORICAL_COLS],
        make_relevance(train_df["finish_position"]),
        group=race_group_sizes(train_df),
        categorical_feature=CATEGORICAL_COLS,
    )
    return ranker


def ranking_metrics(test_df: pd.DataFrame, classifier, ranker) -> dict:
    """Per-race top-3 hit rate for classifier, ranker and the grid baseline."""
    scored = test_df.copy()
    X = scored[NUMERIC_COLS + CATEGORICAL_COLS]
    scored["clf_score"] = classifier.predict_proba(X)[:, 1]
    scored["rank_score"] = ranker.predict(X)
    scored["grid_score"] = -scored["GridPosition"]  # naive baseline: front of the grid
    return {
        "clf_top3_hit_rate": top3_hit_rate(scored, "clf_score"),
        "ranker_top3_hit_rate": top3_hit_rate(scored, "rank_score"),
        "grid_baseline_top3_hit_rate": top3_hit_rate(scored, "grid_score"),
    }


def evaluate_model(model: lgb.LGBMClassifier, test_df: pd.DataFrame) -> dict:
    X_test = test_df[NUMERIC_COLS + CATEGORICAL_COLS]
    y_test = test_df[TARGET_COL]

    proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "roc_auc": roc_auc_score(y_test, proba),
        "average_precision": average_precision_score(y_test, proba),
        "brier_score": brier_score_loss(y_test, proba),
        "log_loss": log_loss(y_test, proba),
    }
    return metrics


CLASSIFIER_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "max_depth": -1,
    "min_child_samples": 15,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": RANDOM_SEED,
    "class_weight": "balanced",  # podiums are ~3/20 of rows per race — imbalanced target
}


def run(params: dict | None = None, all_data: bool = False) -> None:
    """
    Default: train on seasons before HOLDOUT_SEASON and report holdout metrics.
    all_data=True: train on EVERY season for production predictions
    (predict_upcoming, dashboard "Next race"). There is no test set then, so no
    metrics are logged, and evaluate.py refuses to backtest this model on the
    holdout season, which it has already seen.
    """
    params = params or CLASSIFIER_PARAMS

    df = load_features()
    if all_data:
        return _run_all_data(df, params)

    train_df, test_df = temporal_train_test_split(df)
    logger.info("Train rows: %d | Test rows (season %s): %d", len(train_df), HOLDOUT_SEASON, len(test_df))

    mlflow.set_experiment("f1-podium-prediction")
    with mlflow.start_run():
        mlflow.log_params(params)
        mlflow.log_param("holdout_season", HOLDOUT_SEASON)
        mlflow.log_param("trained_on", "seasons_before_holdout")
        mlflow.log_param("n_features", len(NUMERIC_COLS) + len(CATEGORICAL_COLS))

        model = train_model(train_df, params)
        metrics = evaluate_model(model, test_df)

        # Ranker trained in the same MLflow run so both models (and the grid
        # baseline) are compared on the same split in one place.
        ranker = train_ranker(train_df)
        mlflow.log_params({f"ranker_{k}": v for k, v in RANKER_PARAMS.items()})
        metrics.update(ranking_metrics(test_df, model, ranker))

        for name, value in metrics.items():
            mlflow.log_metric(name, value)
        logger.info("Holdout metrics: %s", metrics)

        mlflow.lightgbm.log_model(model, artifact_path="model")
        mlflow.lightgbm.log_model(ranker, artifact_path="ranker")

        joblib.dump(model, MODEL_FILE)
        joblib.dump(ranker, RANKER_FILE)
        logger.info("Models saved -> %s, %s", MODEL_FILE, RANKER_FILE)

        save_reference_predictions(model, train_df, mlflow.active_run().info.run_id)


def _run_all_data(df: pd.DataFrame, params: dict) -> None:
    seasons = sorted(int(s) for s in df["season"].unique())
    logger.info("Training on ALL data: %d rows, seasons %s. No holdout, so no metrics.", len(df), seasons)

    mlflow.set_experiment("f1-podium-prediction")
    with mlflow.start_run():
        mlflow.log_params(params)
        mlflow.log_params({f"ranker_{k}": v for k, v in RANKER_PARAMS.items()})
        mlflow.log_param("holdout_season", "none")
        mlflow.log_param("trained_on", "all_data")
        mlflow.log_param("seasons", ",".join(map(str, seasons)))
        mlflow.log_param("n_features", len(NUMERIC_COLS) + len(CATEGORICAL_COLS))

        model = train_model(df, params)
        ranker = train_ranker(df)
        mlflow.lightgbm.log_model(model, artifact_path="model")
        mlflow.lightgbm.log_model(ranker, artifact_path="ranker")

        joblib.dump(model, MODEL_FILE)
        joblib.dump(ranker, RANKER_FILE)
        logger.info("Models saved -> %s, %s", MODEL_FILE, RANKER_FILE)

        # Also records which seasons the model saw; evaluate.py reads it to block
        # a backtest on a season that was in training.
        save_reference_predictions(model, df, mlflow.active_run().info.run_id)


def save_reference_predictions(model: lgb.LGBMClassifier, train_df: pd.DataFrame, run_id: str) -> None:
    """
    Save the model's predicted probabilities on the training set. This is the
    reference distribution that src/monitoring/drift.py compares each new
    race's predictions against. Saved next to the model (so prediction code
    can find it) and logged to the same MLflow run (so it's versioned with it).
    """
    reference = model.predict_proba(train_df[NUMERIC_COLS + CATEGORICAL_COLS])[:, 1]
    np.save(REFERENCE_PREDICTIONS_FILE, reference)
    REFERENCE_META_FILE.write_text(json.dumps({
        "training_run_id": run_id,
        "n_rows": int(reference.size),
        "seasons": sorted(int(s) for s in train_df["season"].unique()),
    }, indent=2))

    mlflow.log_artifact(str(REFERENCE_PREDICTIONS_FILE), artifact_path="drift_reference")
    mlflow.log_artifact(str(REFERENCE_META_FILE), artifact_path="drift_reference")
    mlflow.log_metrics({
        "reference_mean_proba": float(reference.mean()),
        "reference_p90_proba": float(np.quantile(reference, 0.9)),
    })
    logger.info("Drift reference (%d training predictions) saved -> %s",
                reference.size, REFERENCE_PREDICTIONS_FILE)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train the podium classifier and ranker.")
    parser.add_argument(
        "--all-data", action="store_true",
        help="Train on every season (for predicting upcoming races). Skips the holdout "
             "evaluation; re-run without this flag to backtest.",
    )
    run(all_data=parser.parse_args().all_data)
