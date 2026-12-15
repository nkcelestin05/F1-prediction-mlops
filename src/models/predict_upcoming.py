"""
Predict podium probabilities for an upcoming (not-yet-run) race.

IMPORTANT — timing: this only works AFTER qualifying has finished, because
GridPosition and quali_position are required model inputs and don't exist
until Q3 is over. Running this before qualifying will fail to fetch a
session (FastF1 has nothing to load yet).

This reuses the EXACT SAME feature functions as src/features/build_features.py
by appending a "stub" row for the upcoming race onto the historical data and
running it through the identical pipeline. That guarantees train/predict
feature parity — a common, hard-to-spot bug is computing features slightly
differently at prediction time than at training time.

Usage (run AFTER qualifying finishes):
    python -m src.models.predict_upcoming --season 2026 --round 17 --event "Azerbaijan Grand Prix"
"""
import argparse
import logging
from datetime import date

import fastf1
import joblib
import pandas as pd

from src.utils.config import RAW_RESULTS_FILE, RAW_QUALI_FILE, MODEL_FILE, FASTF1_CACHE_DIR
from src.features.build_features import (
    add_target,
    add_grid_features,
    add_rolling_form_features,
    add_team_form_features,
    add_track_history_features,
    add_season_progress_features,
)
from src.models.train import NUMERIC_COLS, CATEGORICAL_COLS
from src.monitoring.drift import log_race_drift

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

fastf1.Cache.enable_cache(str(FASTF1_CACHE_DIR))


def fetch_quali_for_target(season: int, round_number: int, event_name: str) -> pd.DataFrame:
    """Pull qualifying results for the target race. Only works once Q3 has finished."""
    session = fastf1.get_session(season, round_number, "Q")
    session.load(laps=False, telemetry=False, weather=False, messages=False)
    results = session.results.copy()
    if results is None or results.empty:
        raise RuntimeError(
            f"No qualifying results available yet for {season} round {round_number}. "
            "Qualifying probably hasn't finished — try again after Q3."
        )
    results["season"] = season
    results["round"] = round_number
    results["event_name"] = event_name
    return results[["season", "round", "event_name", "DriverNumber", "Abbreviation", "TeamName", "Position"]]


def find_next_race(today: date | None = None, schedule_loader=None) -> dict | None:
    """
    The first Grand Prix whose race day is today or later. Looks at this year's
    calendar, then next year's (so in December it finds next season's opener).
    Returns {season, round, event_name, race_date} or None if no calendar is
    published yet.

    `schedule_loader` is injectable so tests don't need the network.
    """
    today = today or date.today()
    schedule_loader = schedule_loader or (
        lambda year: fastf1.get_event_schedule(year, include_testing=False)
    )
    for season in (today.year, today.year + 1):
        try:
            schedule = schedule_loader(season)
        except Exception as exc:  # calendar not published / network issue
            logger.warning("No %s calendar available: %s", season, exc)
            continue
        if schedule is None or schedule.empty:
            continue
        race_dates = pd.to_datetime(schedule["EventDate"]).dt.date
        upcoming = schedule[race_dates >= today]
        if not upcoming.empty:
            event = upcoming.iloc[0]
            return {
                "season": season,
                "round": int(event["RoundNumber"]),
                "event_name": event["EventName"],
                "race_date": pd.to_datetime(event["EventDate"]).date(),
            }
    return None


def _before(df: pd.DataFrame, season: int, round_number: int) -> pd.DataFrame:
    """
    Keep only races strictly before (season, round_number).

    For a genuinely upcoming race this drops nothing. For a race that has
    already happened and been ingested (e.g. replaying it as a backtest), it
    removes that race's own result and every later race, so the prediction
    uses exactly the information that existed on the Saturday night.
    """
    order = df["season"] * 100 + df["round"]
    return df[order < season * 100 + round_number]


def build_stub_race_row(quali_row: pd.Series) -> dict:
    """
    A placeholder race-result row for a race that hasn't happened yet.

    CAVEAT: GridPosition is assumed equal to qualifying position. In reality
    F1 sometimes applies grid penalties between quali and the race (engine
    component changes, impeding penalties, etc.) — check the official
    starting grid once published (usually Saturday evening / race morning)
    and override grid_position_overrides if it differs from raw quali order.
    """
    return {
        "season": quali_row["season"],
        "round": quali_row["round"],
        "event_name": quali_row["event_name"],
        "DriverNumber": quali_row["DriverNumber"],
        "Abbreviation": quali_row["Abbreviation"],
        "TeamName": quali_row["TeamName"],
        "GridPosition": quali_row["Position"],
        "Position": None,
        "Points": None,
        "Status": None,
        "air_temp": None,
        "track_temp": None,
        "rainfall": None,
    }


def predict_upcoming(
    season: int,
    round_number: int,
    event_name: str,
    grid_position_overrides: dict[str, int] | None = None,
    log_drift: bool = True,
    model=None,
    ranker=None,
) -> pd.DataFrame:
    """
    Podium probabilities for one race, using history from strictly earlier races.

    `model` / `ranker` default to the saved models; pass your own to score with
    a model trained on a different cutoff (see scripts/live_backtest.py). If a
    ranker is given, its per-race score is returned too (as `ranker_score`).
    """
    races = _before(pd.read_parquet(RAW_RESULTS_FILE), season, round_number)
    quali_hist = _before(pd.read_parquet(RAW_QUALI_FILE), season, round_number)

    target_quali = fetch_quali_for_target(season, round_number, event_name)
    logger.info("Fetched qualifying for %s %s: %d drivers", season, event_name, len(target_quali))

    stub_rows = pd.DataFrame([build_stub_race_row(row) for _, row in target_quali.iterrows()])
    if grid_position_overrides:
        for abbr, grid_pos in grid_position_overrides.items():
            stub_rows.loc[stub_rows["Abbreviation"] == abbr, "GridPosition"] = grid_pos
            logger.info("Applied grid penalty override: %s -> P%s", abbr, grid_pos)

    races_plus_stub = pd.concat([races, stub_rows], ignore_index=True)
    quali_plus_target = pd.concat([quali_hist, target_quali], ignore_index=True)

    # Same pipeline as build_features.py, in the same order. Because every
    # rolling/expanding feature uses shift(1), the stub row (which has no
    # Position/Points) only ever gets USED as history for races after it —
    # never AS a source of leakage into itself or prior rows.
    df = add_target(races_plus_stub)
    df = add_grid_features(df, quali_plus_target)
    df = add_rolling_form_features(df)
    df = add_team_form_features(df)
    df = add_track_history_features(df)
    df = add_season_progress_features(df)
    df["rainfall"] = df["rainfall"].astype("boolean").fillna(False).astype(int)

    upcoming = df[(df["season"] == season) & (df["round"] == round_number)].copy()
    if upcoming.empty:
        raise RuntimeError("No feature rows produced for the target race — check season/round.")

    for col in CATEGORICAL_COLS:
        upcoming[col] = upcoming[col].astype("category")

    model = model if model is not None else joblib.load(MODEL_FILE)
    X = upcoming[NUMERIC_COLS + CATEGORICAL_COLS]
    upcoming["podium_probability"] = model.predict_proba(X)[:, 1]
    output_cols = ["Abbreviation", "TeamName", "GridPosition", "podium_probability"]
    if ranker is not None:
        upcoming["ranker_score"] = ranker.predict(X)
        output_cols.append("ranker_score")

    if log_drift:
        # Monitoring must never block a prediction: if the reference is missing
        # or MLflow is unavailable, warn and carry on.
        try:
            log_race_drift(upcoming["podium_probability"].to_numpy(), season, round_number, event_name)
        except Exception as exc:
            logger.warning("Drift logging skipped: %s", exc)

    result = (
        upcoming[output_cols]
        .sort_values("podium_probability", ascending=False)
        .reset_index(drop=True)
    )
    result.index += 1
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict podium probabilities for an upcoming race")
    parser.add_argument("--season", type=int, required=True)
    parser.add_argument("--round", type=int, required=True, dest="round_number")
    parser.add_argument("--event", type=str, required=True, dest="event_name")
    parser.add_argument("--no-drift-log", action="store_false", dest="log_drift",
                        help="Skip logging prediction drift to MLflow")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    predictions = predict_upcoming(args.season, args.round_number, args.event_name,
                                   log_drift=args.log_drift)
    print(f"\n=== Podium probability predictions: {args.event_name} ({args.season}) ===")
    print(predictions.to_string())
