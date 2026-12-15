"""
Tests for the ranking model and the per-race top-3 hit-rate metric used to
compare it with the classifier and the grid baseline.
"""
import numpy as np
import pandas as pd
import pytest

from src.models.evaluate import compare_scorers, per_race_report, score_holdout
from src.models.metrics import exact_podium_rate, podium_hits_per_race, top3_hit_rate
from src.models.train import (
    CATEGORICAL_COLS,
    NUMERIC_COLS,
    make_relevance,
    race_group_sizes,
    temporal_train_test_split,
    train_model,
    train_ranker,
)


def _race(season: int, round_: int, positions: list, grid: list) -> pd.DataFrame:
    n = len(positions)
    return pd.DataFrame({
        "season": season,
        "round": round_,
        "event_name": f"GP {round_}",
        "Abbreviation": [f"D{i:02d}" for i in range(n)],
        "GridPosition": grid,
        "finish_position": positions,
        "podium": [int(p is not None and p <= 3) for p in positions],
    })


def test_make_relevance_grades_podium_and_zeroes_the_rest():
    labels = make_relevance(pd.Series([1, 2, 3, 4, 20, np.nan]))
    assert labels.tolist() == [3, 2, 1, 0, 0, 0]


def test_race_group_sizes_counts_rows_per_race_in_order():
    df = pd.concat([_race(2024, 1, [1, 2, 3], [1, 2, 3]),
                    _race(2024, 2, [1, 2, 3, 4], [1, 2, 3, 4])])
    assert race_group_sizes(df) == [3, 4]


def test_hit_rate_counts_overlap_with_real_podium():
    race = _race(2024, 1, [1, 2, 3, 4, 5], [1, 2, 3, 4, 5])
    race["score"] = [0.9, 0.8, 0.1, 0.7, 0.0]  # picks D00, D01, D03 -> 2 of 3 correct
    hits = podium_hits_per_race(race, "score")
    assert hits["correct_podium_picks"].tolist() == [2]
    assert top3_hit_rate(race, "score") == pytest.approx(2 / 3)
    assert exact_podium_rate(race, "score") == 0.0


def test_hit_rate_ties_broken_by_grid_position():
    race = _race(2024, 1, [1, 2, 3, 4], [4, 1, 2, 3])
    race["score"] = 0.5  # all tied -> top 3 by grid = D01, D02, D03
    assert podium_hits_per_race(race, "score")["predicted_top3"].iloc[0] == "D01, D02, D03"


def test_fallback_split_keeps_whole_races_together():
    df = pd.concat([_race(2024, r, list(range(1, 11)), list(range(1, 11))) for r in range(1, 11)])
    train_df, test_df = temporal_train_test_split(df)  # no 2025 rows -> fallback
    train_races = set(zip(train_df["season"], train_df["round"]))
    test_races = set(zip(test_df["season"], test_df["round"]))
    assert train_races.isdisjoint(test_races)
    assert len(train_df) + len(test_df) == len(df)
    assert test_df.groupby("round").size().eq(10).all()


def test_temporal_split_never_trains_on_seasons_after_holdout():
    df = pd.concat([_race(s, 1, [1, 2, 3], [1, 2, 3]) for s in (2023, 2024, 2025, 2026)])
    train_df, test_df = temporal_train_test_split(df)  # HOLDOUT_SEASON = 2025
    assert set(train_df["season"]) == {2023, 2024}
    assert set(test_df["season"]) == {2025}


@pytest.fixture
def synthetic_features() -> pd.DataFrame:
    """Small feature table where finishing order mostly follows grid position."""
    rng = np.random.default_rng(42)
    frames = []
    for season in (2024, 2025):
        for round_ in range(1, 9):
            n = 20
            grid = rng.permutation(np.arange(1, n + 1))
            finish = np.argsort(np.argsort(grid + rng.normal(0, 3, n))) + 1
            df = pd.DataFrame({
                "season": season, "round": round_, "event_name": f"GP {round_}",
                "Abbreviation": [f"D{i:02d}" for i in range(n)],
                "TeamName": [f"T{i // 2}" for i in range(n)],
                "GridPosition": grid.astype(float), "quali_position": grid.astype(float),
                "finish_position": finish.astype(float), "podium": (finish <= 3).astype(int),
            })
            frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    for col in NUMERIC_COLS:
        if col not in df:
            df[col] = rng.normal(size=len(df))
    df["grid_vs_quali_delta"] = 0.0
    for col in CATEGORICAL_COLS:
        df[col] = df[col].astype("category")
    return df


def test_both_models_train_and_compare(synthetic_features):
    small = {"n_estimators": 20, "min_child_samples": 5, "verbose": -1}
    train_df, test_df = temporal_train_test_split(synthetic_features)
    clf = train_model(train_df, {**small, "class_weight": "balanced"})
    ranker = train_ranker(train_df, {"objective": "lambdarank", **small})

    scored = score_holdout(test_df, clf, ranker)
    summary = compare_scorers(scored).set_index("scorer")
    assert set(summary.index) == {"classifier", "ranker", "grid baseline"}
    assert summary["top3_hit_rate"].between(0, 1).all()

    races = per_race_report(scored)
    assert len(races) == 8
    assert {"classifier", "ranker", "grid baseline", "actual_podium"} <= set(races.columns)


def test_backtest_blocked_when_model_trained_on_holdout(tmp_path, monkeypatch):
    """A model from `train --all-data` has seen the holdout season: no backtest."""
    import json

    from src.models import evaluate

    meta = tmp_path / "reference_predictions.json"
    monkeypatch.setattr(evaluate, "REFERENCE_META_FILE", meta)

    meta.write_text(json.dumps({"seasons": [2022, 2023, 2024]}))
    assert evaluate.holdout_leak_reason() is None

    meta.write_text(json.dumps({"seasons": [2022, 2023, 2024, 2025, 2026]}))
    assert "2025" in evaluate.holdout_leak_reason()

    monkeypatch.setattr(evaluate, "FEATURES_FILE", tmp_path / "f.parquet")
    monkeypatch.setattr(evaluate, "MODEL_FILE", meta)  # any existing file
    monkeypatch.setattr(evaluate, "RANKER_FILE", meta)
    (tmp_path / "f.parquet").write_text("")
    assert evaluate.backtest() is None  # refuses before even reading features


def test_walk_forward_selects_last_races_across_seasons():
    from scripts.walk_forward import select_races

    df = pd.concat([_race(s, r, [1, 2, 3], [1, 2, 3]) for s in (2025, 2026) for r in (1, 2, 3)])
    assert select_races(df, last=4) == [(2025, 3), (2026, 1), (2026, 2), (2026, 3)]
    assert select_races(df, season=2025) == [(2025, 1), (2025, 2), (2025, 3)]


def test_quality_gate_fails_only_beyond_tolerance():
    from scripts.walk_forward import gate

    def summary(clf, grid):
        return pd.DataFrame({"scorer": ["classifier", "ranker", "grid baseline"],
                             "top3_hit_rate": [clf, 0.5, grid]})

    assert gate(summary(0.62, 0.59), 0.10)[0]        # ahead of the grid
    assert gate(summary(0.55, 0.62), 0.10)[0]        # 7 points behind: within tolerance
    passed, delta = gate(summary(0.45, 0.62), 0.10)  # 17 points behind: fail
    assert not passed and delta == pytest.approx(-0.17)
