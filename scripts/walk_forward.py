"""
Walk-forward backtest over one season: before EACH race, retrain the classifier
and ranker on every race strictly before it, then predict that race. This is how
the model would actually be used week to week, so it learns from the season as
it goes (important in 2026, a new regulation era with new teams).

Scores come from the feature table, so the grid is the OFFICIAL starting grid
(penalties applied). Features only use earlier races; see CLAUDE.md and the
leakage tests. The models trained here are NOT saved.

Usage:
    python scripts/walk_forward.py --season 2026
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.models.evaluate import compare_scorers, per_race_report, score_holdout  # noqa: E402
from src.models.train import CLASSIFIER_PARAMS, load_features, train_model, train_ranker  # noqa: E402

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s")


def walk_forward(season: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = load_features()
    order = df["season"] * 100 + df["round"]
    scored = []
    for round_number in sorted(df.loc[df["season"] == season, "round"].unique()):
        target = season * 100 + round_number
        train_df = df[order < target]
        test_df = df[order == target]
        clf = train_model(train_df, {**CLASSIFIER_PARAMS, "verbose": -1})
        ranker = train_ranker(train_df)
        scored.append(score_holdout(test_df, clf, ranker))
        print(f"  R{round_number:>2}: trained on {train_df[['season', 'round']].drop_duplicates().shape[0]} races",
              file=sys.stderr)
    scored = pd.concat(scored, ignore_index=True)
    return compare_scorers(scored), per_race_report(scored)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--season", type=int, required=True)
    args = parser.parse_args()

    summary, races = walk_forward(args.season)
    print(f"\n=== Walk-forward, season {args.season} (correct podium picks out of 3) ===")
    print(races.to_string(index=False))
    print(f"\n=== Comparison over {len(races)} races ===")
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
