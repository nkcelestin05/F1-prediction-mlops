"""
Build the model-ready feature table from raw race + qualifying data.

Design choice: every feature here is computed using ONLY information known
*before* the race starts (grid position, rolling historical form, season-to-date
points, track history). This avoids leakage — a common bug in "F1 prediction"
tutorials that accidentally use race-day results as inputs.

Usage:
    python -m src.features.build_features
"""
import logging

import numpy as np
import pandas as pd

from src.utils.config import (
    RAW_RESULTS_FILE,
    RAW_QUALI_FILE,
    FEATURES_FILE,
    FORM_WINDOW,
    TARGET_COL,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    races = pd.read_parquet(RAW_RESULTS_FILE)
    quali = pd.read_parquet(RAW_QUALI_FILE)
    return races, quali


def _clean_position(series: pd.Series) -> pd.Series:
    """Positions come back as strings/floats with NaN for DNS/DNQ — coerce to numeric."""
    return pd.to_numeric(series, errors="coerce")


def add_target(races: pd.DataFrame) -> pd.DataFrame:
    races = races.copy()
    races["Position"] = _clean_position(races["Position"])
    # Points can arrive as object dtype (e.g. predict_upcoming's stub rows hold None)
    races["Points"] = pd.to_numeric(races["Points"], errors="coerce")
    races[TARGET_COL] = (races["Position"] <= 3).astype(int)
    return races


def add_grid_features(races: pd.DataFrame, quali: pd.DataFrame) -> pd.DataFrame:
    """Attach starting grid position (from race results, which reflects grid
    penalties applied after qualifying) and qualifying position separately."""
    races = races.copy()
    races["GridPosition"] = _clean_position(races["GridPosition"])
    # Ergast/Jolpica record a pit-lane start as grid 0. Left as-is, the model
    # would read it as BETTER than pole, so move it to the back of that race's field.
    field_size = races.groupby(["season", "round"])["Abbreviation"].transform("size")
    races["GridPosition"] = races["GridPosition"].mask(races["GridPosition"] == 0, field_size)

    quali_pos = quali[["season", "round", "Abbreviation", "Position"]].rename(
        columns={"Position": "quali_position"}
    )
    quali_pos["quali_position"] = _clean_position(quali_pos["quali_position"])

    merged = races.merge(quali_pos, on=["season", "round", "Abbreviation"], how="left")
    merged["grid_vs_quali_delta"] = merged["GridPosition"] - merged["quali_position"]
    return merged


def add_rolling_form_features(df: pd.DataFrame, window: int = FORM_WINDOW) -> pd.DataFrame:
    """
    Rolling driver form, computed WITHOUT leaking the current race:
    for each row, only races strictly before it (chronological order) are used.
    """
    df = df.sort_values(["Abbreviation", "season", "round"]).copy()

    # groupby(...)[col].transform(...) instead of groupby(...).apply(fn): same
    # result, but it only touches the column being computed, which avoids the
    # pandas 2.2 DeprecationWarning about apply() operating on grouping columns.
    by_driver = df.groupby("Abbreviation")
    df["driver_avg_finish_last_n"] = by_driver["Position"].transform(
        lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    df["driver_avg_points_last_n"] = by_driver["Points"].transform(
        lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    df["driver_podiums_last_n"] = by_driver[TARGET_COL].transform(
        lambda s: s.shift(1).rolling(window, min_periods=1).sum())
    return df


def add_team_form_features(df: pd.DataFrame, window: int = FORM_WINDOW) -> pd.DataFrame:
    """
    Team's average points per driver over its last N races, BEFORE this race.

    Leakage fix: the original version shifted by one ROW within each team. A team
    has two drivers per race, so for the second driver the "previous row" was the
    teammate in the SAME race, leaking that race's result. Now we first collapse
    to one row per (team, race), shift by one RACE, then merge back, so both
    teammates get the same value, built only from earlier races.
    """
    team_races = (
        df.groupby(["TeamName", "season", "round"], as_index=False, observed=True)["Points"]
        .mean()
        .sort_values(["TeamName", "season", "round"])
    )
    team_races["team_avg_points_last_n"] = team_races.groupby("TeamName", observed=True)["Points"].transform(
        lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    return df.merge(
        team_races[["TeamName", "season", "round", "team_avg_points_last_n"]],
        on=["TeamName", "season", "round"], how="left",
    )


def add_track_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """How has this driver historically performed at this specific track?"""
    df = df.sort_values(["Abbreviation", "event_name", "season"]).copy()
    df["driver_track_avg_finish"] = df.groupby(["Abbreviation", "event_name"])["Position"].transform(
        lambda s: s.shift(1).expanding().mean())
    return df


def add_season_progress_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Driver's cumulative points this season BEFORE this race.

    Leakage fix: the original did groupby(...).cumsum().shift(1). The shift ran on
    the whole column, not per group, so a driver's first race of a season got the
    PREVIOUS driver's (or the previous season's) running total. The shift now runs
    inside each (driver, season) group.
    """
    df = df.sort_values(["Abbreviation", "season", "round"]).copy()
    df["season_points_before_race"] = (
        df.groupby(["Abbreviation", "season"])["Points"]
        .transform(lambda s: s.cumsum().shift(1))
        .fillna(0)
    )
    return df


def build_feature_table() -> pd.DataFrame:
    races, quali = load_raw()
    races = add_target(races)
    df = add_grid_features(races, quali)
    df = add_rolling_form_features(df)
    df = add_team_form_features(df)
    df = add_track_history_features(df)
    df = add_season_progress_features(df)

    # Nullable boolean first: fillna on an object column triggers a pandas downcasting FutureWarning.
    df["rainfall"] = df["rainfall"].astype("boolean").fillna(False).astype(int)
    df["finish_position"] = df["Position"]

    feature_cols = [
        "season", "round", "event_name", "Abbreviation", "TeamName",
        "GridPosition", "quali_position", "grid_vs_quali_delta",
        "driver_avg_finish_last_n", "driver_avg_points_last_n", "driver_podiums_last_n",
        "team_avg_points_last_n", "driver_track_avg_finish", "season_points_before_race",
        "air_temp", "track_temp", "rainfall",
        TARGET_COL,
        # Label only, never a model input: graded relevance for the ranking model
        # (P1 > P2 > P3 > rest). Kept next to the target for the same reason.
        "finish_position",
    ]
    df = df[[c for c in feature_cols if c in df.columns]]

    # Rows with no grid/quali position (DNS etc.) aren't useful training examples
    df = df.dropna(subset=["GridPosition"])

    logger.info("Built feature table: %d rows, %d columns", *df.shape)
    return df


if __name__ == "__main__":
    features = build_feature_table()
    features.to_parquet(FEATURES_FILE, index=False)
    logger.info("Saved features -> %s", FEATURES_FILE)
