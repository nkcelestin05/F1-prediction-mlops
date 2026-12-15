"""
Race-level ranking metrics shared by train.py (logged to MLflow) and
evaluate.py (backtest report).

Why a separate module: evaluate.py imports from train.py, so train.py can't
import from evaluate.py without a circular import.
"""
import numpy as np
import pandas as pd

from src.utils.config import TARGET_COL


def podium_hits_per_race(df: pd.DataFrame, score_col: str) -> pd.DataFrame:
    """
    For each race, take the 3 drivers with the highest `score_col` and count
    how many actually finished on the podium (0-3).

    `score_col` can be any "higher = more likely on the podium" score: a
    classifier probability, a ranker score, or a negated grid position. That's
    what lets the classifier, the ranker and the naive baseline be compared on
    exactly the same metric.

    Ties are broken by GridPosition (better grid slot wins), so the result is
    deterministic.
    """
    rows = []
    for (season, round_), group in df.groupby(["season", "round"], observed=True):
        top3 = group.sort_values([score_col, "GridPosition"], ascending=[False, True]).head(3)
        predicted = set(top3["Abbreviation"])
        actual = set(group.loc[group[TARGET_COL] == 1, "Abbreviation"])
        rows.append({
            "season": season,
            "round": round_,
            "event_name": group["event_name"].iloc[0],
            "correct_podium_picks": len(predicted & actual),
            "predicted_top3": ", ".join(sorted(predicted)),
            "actual_podium": ", ".join(sorted(actual)),
        })
    return pd.DataFrame(rows)


def top3_hit_rate(df: pd.DataFrame, score_col: str) -> float:
    """Average fraction of the real podium found in the model's top 3 (0.0-1.0)."""
    hits = podium_hits_per_race(df, score_col)["correct_podium_picks"]
    return float(hits.mean() / 3) if len(hits) else float("nan")


def exact_podium_rate(df: pd.DataFrame, score_col: str) -> float:
    """Share of races where all 3 podium finishers were in the model's top 3."""
    hits = podium_hits_per_race(df, score_col)["correct_podium_picks"]
    return float(np.mean(hits == 3)) if len(hits) else float("nan")
