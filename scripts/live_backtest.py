"""
Live backtest: replay ONE real race that has already happened, exactly as if
we were running predict_upcoming on the Saturday night after qualifying.

  1. Train the classifier + ranker on every race STRICTLY BEFORE the target race
     (nothing from that weekend or later can leak in).
  2. Predict with grid = qualifying order — what predict_upcoming does by default,
     before the official starting grid is published.
  3. Compare qualifying order with the OFFICIAL starting grid and turn every
     difference (grid penalties, pit-lane starts) into grid_position_overrides,
     then predict again.
  4. Compare both against the actual result, alongside the naive grid baseline.

The models trained here are NOT saved: models/model.pkl (the main model) is untouched.

Usage:
    python scripts/live_backtest.py --season 2026 --round 15 --event "Azerbaijan Grand Prix"
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import fastf1  # noqa: E402
import pandas as pd  # noqa: E402

from src.models.predict_upcoming import predict_upcoming  # noqa: E402
from src.models.train import (  # noqa: E402
    CLASSIFIER_PARAMS,
    load_features,
    train_model,
    train_ranker,
)
from src.utils.config import FASTF1_CACHE_DIR  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("live_backtest")
fastf1.Cache.enable_cache(str(FASTF1_CACHE_DIR))


def train_before(season: int, round_number: int):
    df = load_features()
    train_df = df[df["season"] * 100 + df["round"] < season * 100 + round_number]
    logger.info("Training on %d rows from %d races before %s R%s",
                len(train_df), train_df[["season", "round"]].drop_duplicates().shape[0],
                season, round_number)
    return train_model(train_df, CLASSIFIER_PARAMS), train_ranker(train_df), train_df


def actual_result(season: int, round_number: int) -> pd.DataFrame:
    """Official starting grid + finishing order (only used AFTER predicting)."""
    s = fastf1.get_session(season, round_number, "R")
    s.load(laps=False, telemetry=False, weather=False, messages=False)
    r = s.results[["Abbreviation", "TeamName", "GridPosition", "Position", "Status"]].copy()
    r["GridPosition"] = pd.to_numeric(r["GridPosition"], errors="coerce")
    r["Position"] = pd.to_numeric(r["Position"], errors="coerce")
    return r


def quali_order(season: int, round_number: int) -> pd.DataFrame:
    s = fastf1.get_session(season, round_number, "Q")
    s.load(laps=False, telemetry=False, weather=False, messages=False)
    q = s.results[["Abbreviation", "Position"]].rename(columns={"Position": "quali_position"})
    q["quali_position"] = pd.to_numeric(q["quali_position"], errors="coerce")
    return q


def grid_overrides(quali: pd.DataFrame, actual: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """
    Every driver whose official grid slot differs from their qualifying position.

    Ergast/Jolpica records a pit-lane start as grid 0; for the model that would
    look BETTER than pole, so it's mapped to the back of the grid (field size).
    """
    m = quali.merge(actual[["Abbreviation", "GridPosition"]], on="Abbreviation", how="outer")
    field = len(m)
    m["official_grid"] = m["GridPosition"].where(m["GridPosition"] > 0, field)
    m["pit_lane_start"] = m["GridPosition"].eq(0)
    changed = m[m["official_grid"] != m["quali_position"]].sort_values("official_grid")
    overrides = {r.Abbreviation: int(r.official_grid) for r in changed.itertuples()}
    return overrides, changed[["Abbreviation", "quali_position", "official_grid", "pit_lane_start"]]


def top3(df: pd.DataFrame, col: str, ascending: bool = False) -> list[str]:
    return df.sort_values([col, "GridPosition"], ascending=[ascending, True])["Abbreviation"].head(3).tolist()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--season", type=int, required=True)
    p.add_argument("--round", type=int, required=True, dest="round_number")
    p.add_argument("--event", required=True, dest="event_name")
    a = p.parse_args()

    clf, ranker, train_df = train_before(a.season, a.round_number)

    # Saturday-night prediction: grid = qualifying order.
    pred_q = predict_upcoming(a.season, a.round_number, a.event_name,
                              log_drift=False, model=clf, ranker=ranker)

    # Now (and only now) look at what actually happened.
    actual = actual_result(a.season, a.round_number)
    quali = quali_order(a.season, a.round_number)
    overrides, changes = grid_overrides(quali, actual)
    pred_g = predict_upcoming(a.season, a.round_number, a.event_name,
                              grid_position_overrides=overrides,
                              log_drift=False, model=clf, ranker=ranker)

    podium = actual.sort_values("Position").head(3)["Abbreviation"].tolist()
    official = actual.assign(official_grid=actual["GridPosition"].where(actual["GridPosition"] > 0, len(actual)))
    picks = {
        "Classifier, grid = quali order": top3(pred_q, "podium_probability"),
        "Classifier, official grid (overrides)": top3(pred_g, "podium_probability"),
        "Ranker, grid = quali order": top3(pred_q, "ranker_score"),
        "Ranker, official grid (overrides)": top3(pred_g, "ranker_score"),
        "Baseline: top 3 in qualifying": quali.sort_values("quali_position")["Abbreviation"].head(3).tolist(),
        "Baseline: top 3 on official grid": official.sort_values("official_grid")["Abbreviation"].head(3).tolist(),
    }

    unseen_teams = sorted(set(actual["TeamName"]) - set(train_df["TeamName"].astype(str)))

    # ---- Markdown report ----
    out = []
    out.append(f"### {a.event_name} {a.season} (round {a.round_number})\n")
    out.append(f"Actual podium: **{', '.join(podium)}**\n")
    out.append("| Scorer | Predicted top 3 | Correct |")
    out.append("|---|---|---|")
    for name, top in picks.items():
        out.append(f"| {name} | {', '.join(top)} | {len(set(top) & set(podium))}/3 |")
    out.append("")
    out.append("**Grid changes between qualifying and the official start:**\n")
    if changes.empty:
        out.append("None, so the official grid matched qualifying order and no overrides were needed.\n")
    else:
        out.append("| Driver | Qualified | Started | Note |")
        out.append("|---|---|---|---|")
        for r in changes.itertuples():
            note = "pit-lane start" if r.pit_lane_start else ""
            out.append(f"| {r.Abbreviation} | P{r.quali_position:.0f} | P{r.official_grid:.0f} | {note} |")
        out.append("")
    merged = pred_g.merge(actual[["Abbreviation", "Position", "Status"]], on="Abbreviation", how="left")
    merged = merged.rename(columns={"Position": "finished", "GridPosition": "grid"})
    out.append("<details><summary>Full predictions (official grid) vs. result</summary>\n")
    out.append("| Driver | Team | Grid | Podium prob. | Ranker score | Finished |")
    out.append("|---|---|---|---|---|---|")
    for r in merged.itertuples():
        fin = f"P{r.finished:.0f}" if pd.notna(r.finished) else (r.Status or "DNF")
        out.append(f"| {r.Abbreviation} | {r.TeamName} | P{r.grid:.0f} | {r.podium_probability:.1%} "
                   f"| {r.ranker_score:+.2f} | {fin} |")
    out.append("\n</details>\n")
    out.append(f"Trained on {train_df[['season', 'round']].drop_duplicates().shape[0]} races "
               f"({len(train_df)} driver-race rows) before this one."
               + (f" Teams never seen in training: {', '.join(unseen_teams)}." if unseen_teams else ""))
    print("\n" + "\n".join(out))


if __name__ == "__main__":
    main()
