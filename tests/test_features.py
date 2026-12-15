"""
Unit tests for feature engineering — the most important tests in this repo,
since silent leakage bugs in rolling/expanding features are the easiest way
to end up with a model that looks great in backtesting and is useless live.
"""
import pandas as pd
import pytest

from src.features.build_features import (
    add_target,
    add_grid_features,
    add_rolling_form_features,
    add_season_progress_features,
    add_team_form_features,
    add_track_history_features,
)


@pytest.fixture
def sample_races() -> pd.DataFrame:
    return pd.DataFrame({
        "season": [2023, 2023, 2023, 2023],
        "round": [1, 2, 3, 4],
        "event_name": ["A", "B", "C", "D"],
        "Abbreviation": ["VER", "VER", "VER", "VER"],
        "TeamName": ["Red Bull"] * 4,
        "Position": [1, 2, 1, 5],
        "Points": [25, 18, 25, 10],
        "GridPosition": [1, 1, 2, 3],
    })


def test_add_target_marks_podium_correctly(sample_races):
    df = add_target(sample_races)
    assert df["podium"].tolist() == [1, 1, 1, 0]


def test_rolling_form_has_no_lookahead_leakage(sample_races):
    """
    The rolling average for race N must only use races 1..N-1. If row 1
    (the driver's first ever race) has a non-null rolling average, that's
    a leakage bug — there's no prior history to average.
    """
    df = add_target(sample_races)
    df = add_rolling_form_features(df, window=5)
    first_race = df.iloc[0]
    assert pd.isna(first_race["driver_avg_finish_last_n"])


def test_rolling_form_uses_only_prior_races(sample_races):
    df = add_target(sample_races)
    df = add_rolling_form_features(df, window=5)
    # Row for round 3: should average positions from rounds 1 and 2 only -> (1+2)/2 = 1.5
    row_round_3 = df[df["round"] == 3].iloc[0]
    assert row_round_3["driver_avg_finish_last_n"] == pytest.approx(1.5)


def test_season_points_before_race_excludes_current_race(sample_races):
    df = add_target(sample_races)
    df = add_season_progress_features(df)
    # Before round 3, driver has scored 25 + 18 = 43 points (rounds 1 & 2 only)
    row_round_3 = df[df["round"] == 3].iloc[0]
    assert row_round_3["season_points_before_race"] == pytest.approx(43.0)


@pytest.fixture
def two_driver_races() -> pd.DataFrame:
    """Two teammates over three races, plus a second season for one of them."""
    return pd.DataFrame({
        "season": [2023, 2023, 2023, 2023, 2023, 2023, 2024],
        "round": [1, 1, 2, 2, 3, 3, 1],
        "event_name": ["A", "A", "B", "B", "C", "C", "A"],
        "Abbreviation": ["HAM", "RUS", "HAM", "RUS", "HAM", "RUS", "HAM"],
        "TeamName": ["Mercedes"] * 7,
        "Position": [1, 4, 2, 10, 3, 5, 6],
        "Points": [25, 12, 18, 1, 15, 10, 8],
        "GridPosition": [1, 3, 2, 8, 4, 5, 6],
    })


def test_season_points_do_not_carry_over_between_drivers(two_driver_races):
    """Regression: the shift used to run across groups, so RUS's first race
    inherited HAM's running total."""
    df = add_season_progress_features(add_target(two_driver_races))
    first_races = df[(df["season"] == 2023) & (df["round"] == 1)]
    assert first_races["season_points_before_race"].tolist() == [0.0, 0.0]


def test_season_points_reset_each_season(two_driver_races):
    df = add_season_progress_features(add_target(two_driver_races))
    ham_2024 = df[(df["Abbreviation"] == "HAM") & (df["season"] == 2024)].iloc[0]
    assert ham_2024["season_points_before_race"] == 0.0


def test_team_form_excludes_teammate_in_same_race(two_driver_races):
    """Regression: shifting by one ROW let the second teammate see the first
    teammate's result from the SAME race."""
    df = add_team_form_features(add_target(two_driver_races), window=5)
    round_1 = df[(df["season"] == 2023) & (df["round"] == 1)]
    assert round_1["team_avg_points_last_n"].isna().all()  # no prior team races at all

    round_2 = df[(df["season"] == 2023) & (df["round"] == 2)]
    # Only round 1 counts: mean points per driver = (25 + 12) / 2 = 18.5, same for both
    assert round_2["team_avg_points_last_n"].tolist() == [pytest.approx(18.5)] * 2


def test_team_form_uses_last_n_races(two_driver_races):
    df = add_team_form_features(add_target(two_driver_races), window=2)
    round_3 = df[(df["season"] == 2023) & (df["round"] == 3)].iloc[0]
    # Rounds 1 and 2: mean of 18.5 and (18 + 1) / 2 = 9.5 -> 14.0
    assert round_3["team_avg_points_last_n"] == pytest.approx(14.0)


def test_feature_functions_emit_no_pandas_deprecation_warnings(two_driver_races):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        df = add_target(two_driver_races)
        df = add_rolling_form_features(df)
        df = add_team_form_features(df)
        df = add_track_history_features(df)
        add_season_progress_features(df)


def test_pit_lane_start_moves_to_back_of_grid():
    races = add_target(pd.DataFrame({
        "season": [2026] * 4, "round": [15] * 4, "event_name": ["Baku"] * 4,
        "Abbreviation": ["AAA", "BBB", "CCC", "DDD"], "TeamName": ["T"] * 4,
        "Position": [1, 2, 3, 4], "Points": [25, 18, 15, 12],
        "GridPosition": [1, 2, 0, 3],  # CCC started from the pit lane
    }))
    quali = pd.DataFrame({"season": [2026] * 4, "round": [15] * 4,
                          "Abbreviation": ["AAA", "BBB", "CCC", "DDD"], "Position": [1, 2, 3, 4]})
    df = add_grid_features(races, quali).set_index("Abbreviation")
    assert df.loc["CCC", "GridPosition"] == 4  # back of a 4-car field, not "P0"
    assert df.loc["CCC", "grid_vs_quali_delta"] == 1


def test_first_race_of_season_has_zero_points_before_race(sample_races):
    df = add_target(sample_races)
    df = add_season_progress_features(df)
    row_round_1 = df[df["round"] == 1].iloc[0]
    assert row_round_1["season_points_before_race"] == 0.0
