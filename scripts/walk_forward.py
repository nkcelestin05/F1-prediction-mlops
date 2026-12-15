"""
Walk-forward backtest: before EACH race, retrain the classifier and ranker on
every race strictly before it, then predict that race. This is how the model is
actually used week to week, so it learns from the season as it goes (important
in 2026, a new regulation era with new teams).

Scores come from the feature table, so the grid is the OFFICIAL starting grid
(penalties applied). Features only use earlier races; see CLAUDE.md and the
leakage tests. The models trained here are NOT saved.

Quality gate (used by the weekly CI retrain): with --gate-tolerance, exit with
code 1 if the classifier's top-3 hit rate falls more than that far below the
"top 3 on the grid" baseline. Run it on the most recent races (--last N) so it
measures the model on the newest data, not on a fixed old season.

Usage:
    python scripts/walk_forward.py --season 2026
    python scripts/walk_forward.py --last 10 --gate-tolerance 0.10 --output-json models/quality_gate.json
"""
import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.models.evaluate import compare_scorers, per_race_report, score_holdout  # noqa: E402
from src.models.train import CLASSIFIER_PARAMS, load_features, train_model, train_ranker  # noqa: E402

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s")


def select_races(df: pd.DataFrame, season: int | None = None, last: int | None = None) -> list[tuple[int, int]]:
    """(season, round) pairs to replay: one whole season, or the last N races in the data."""
    races = df[["season", "round"]].drop_duplicates().sort_values(["season", "round"])
    if season is not None:
        races = races[races["season"] == season]
    if last is not None:
        races = races.tail(last)
    return [(int(s), int(r)) for s, r in races.itertuples(index=False)]


def walk_forward(df: pd.DataFrame, races: list[tuple[int, int]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    order = df["season"] * 100 + df["round"]
    scored = []
    for season, round_number in races:
        target = season * 100 + round_number
        train_df = df[order < target]  # strictly earlier races only
        test_df = df[order == target]
        clf = train_model(train_df, {**CLASSIFIER_PARAMS, "verbose": -1})
        ranker = train_ranker(train_df)
        scored.append(score_holdout(test_df, clf, ranker))
        print(f"  {season} R{round_number:>2}: trained on "
              f"{train_df[['season', 'round']].drop_duplicates().shape[0]} races", file=sys.stderr)
    scored = pd.concat(scored, ignore_index=True)
    return compare_scorers(scored), per_race_report(scored)


def gate(summary: pd.DataFrame, tolerance: float) -> tuple[bool, float]:
    """Pass if the classifier is at most `tolerance` below the grid baseline on top-3 hit rate."""
    rates = summary.set_index("scorer")["top3_hit_rate"]
    delta = float(rates["classifier"] - rates["grid baseline"])
    return delta >= -tolerance, delta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--season", type=int, help="replay every race of this season")
    parser.add_argument("--last", type=int, help="replay the last N races in the data")
    parser.add_argument("--gate-tolerance", type=float,
                        help="fail (exit 1) if the classifier is more than this below the grid baseline")
    parser.add_argument("--output-json", type=Path, help="write the summary (and gate result) here")
    args = parser.parse_args()
    if args.season is None and args.last is None:
        parser.error("give --season and/or --last")

    df = load_features()
    races = select_races(df, args.season, args.last)
    if not races:
        sys.exit("No races to replay.")
    summary, per_race = walk_forward(df, races)

    label = f"season {args.season}" if args.last is None else f"last {len(races)} races"
    print(f"\n=== Walk-forward, {label} (correct podium picks out of 3) ===")
    print(per_race.to_string(index=False))
    print(f"\n=== Comparison over {len(per_race)} races ===")
    print(summary.round(3).to_string(index=False))

    result = {
        "races": [f"{s} R{r}" for s, r in races],
        "summary": summary.round(4).to_dict(orient="records"),
    }
    passed = True
    if args.gate_tolerance is not None:
        passed, delta = gate(summary, args.gate_tolerance)
        result["gate"] = {"tolerance": args.gate_tolerance, "classifier_vs_grid": round(delta, 4),
                          "passed": passed}
        print(f"\nQuality gate: classifier vs grid {delta:+.3f} (tolerance -{args.gate_tolerance:.2f}) "
              f"-> {'PASS' if passed else 'FAIL'}")
    if args.output_json:
        args.output_json.write_text(json.dumps(result, indent=2))
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
