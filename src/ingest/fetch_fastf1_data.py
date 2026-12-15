"""
Ingest raw race + qualifying data from FastF1 for a set of seasons.

FastF1 wraps the official F1 timing API. It's rate-limited and slow on cold
cache, so every session we pull is cached locally under `fastf1_cache/` —
re-running this script after the first time is fast and hits disk, not
the network.

Usage:
    python -m src.ingest.fetch_fastf1_data --seasons 2022 2023 2024 2025
"""
import argparse
import logging
import time

import fastf1
import pandas as pd
from fastf1.core import DataNotLoadedError

from src.utils.config import FASTF1_CACHE_DIR, RAW_RESULTS_FILE, RAW_QUALI_FILE

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

fastf1.Cache.enable_cache(str(FASTF1_CACHE_DIR))


def get_season_schedule(season: int) -> pd.DataFrame:
    """Return the event schedule for a season, excluding testing events."""
    schedule = fastf1.get_event_schedule(season, include_testing=False)
    return schedule


def fetch_race_results(season: int, round_number: int, event_name: str) -> pd.DataFrame | None:
    """Pull final race classification for a single Grand Prix."""
    try:
        session = fastf1.get_session(season, round_number, "R")
        session.load(laps=False, telemetry=False, weather=True, messages=False)
    except Exception as exc:  # FastF1 raises broadly for missing/future sessions
        logger.warning("Skipping %s %s (race): %s", season, event_name, exc)
        return None

    results = session.results.copy()
    if results is None or results.empty:
        return None

    results["season"] = season
    results["round"] = round_number
    results["event_name"] = event_name
    # Average track-level weather as simple race-day context features.
    # Weather only comes from the F1 live-timing API; when that's unavailable
    # FastF1 raises DataNotLoadedError on access, so fall back to missing values.
    try:
        weather = session.weather_data
    except DataNotLoadedError:
        weather = None
    if weather is not None and not weather.empty:
        results["air_temp"] = weather["AirTemp"].mean()
        results["track_temp"] = weather["TrackTemp"].mean()
        results["rainfall"] = bool(weather["Rainfall"].any())
    else:
        results["air_temp"] = None
        results["track_temp"] = None
        results["rainfall"] = None

    keep_cols = [
        "season", "round", "event_name", "DriverNumber", "BroadcastName",
        "Abbreviation", "TeamName", "GridPosition", "Position", "Points",
        "Status", "air_temp", "track_temp", "rainfall",
    ]
    return results[[c for c in keep_cols if c in results.columns]]


def fetch_qualifying_results(season: int, round_number: int, event_name: str) -> pd.DataFrame | None:
    """Pull qualifying classification (grid-setting session) for a single GP."""
    try:
        session = fastf1.get_session(season, round_number, "Q")
        session.load(laps=False, telemetry=False, weather=False, messages=False)
    except Exception as exc:
        logger.warning("Skipping %s %s (quali): %s", season, event_name, exc)
        return None

    results = session.results.copy()
    if results is None or results.empty:
        return None

    results["season"] = season
    results["round"] = round_number
    results["event_name"] = event_name

    keep_cols = [
        "season", "round", "event_name", "DriverNumber", "Abbreviation",
        "TeamName", "Position", "Q1", "Q2", "Q3",
    ]
    return results[[c for c in keep_cols if c in results.columns]]


# Calls to keep in reserve before starting a session. One uncached session load
# makes roughly 5-8 requests (session info, driver list, weather, results...).
RATE_LIMIT_HEADROOM = 40


def wait_for_rate_limit_budget(headroom: int = RATE_LIMIT_HEADROOM) -> None:
    """
    FastF1 enforces a client-side hard cap (500 calls/hour across APIs, 200/h
    for ergast.com). Hitting it is nasty: inside session.load() FastF1 catches
    the RateLimitExceededError and just logs it, so the session comes back with
    results or weather silently MISSING. So before each session we check how
    many calls the current hour has left and, if we're close to the cap, sleep
    until enough old calls age out of the window.

    This reads FastF1's internal limiter state (private API, checked against
    the pinned fastf1==3.7.0). If that internal ever changes, this degrades to
    a no-op and the empty-session checks in fetch_seasons still catch gaps.
    """
    try:
        limiters = [
            lim
            for lims in fastf1.req._SessionWithRateLimiting._RATE_LIMITS.values()
            for lim in lims
            if hasattr(lim, "_timestamps")
        ]
    except AttributeError:
        return

    for lim in limiters:
        now = time.time()
        recent = sorted(t for t in lim._timestamps if t > now - lim._interval)
        free = lim._timestamps.maxlen - len(recent)
        if free >= headroom:
            continue
        # Wait until enough of the oldest calls in the window have expired.
        wait_until = recent[headroom - free - 1] + lim._interval + 1
        wait = max(0.0, wait_until - now)
        logger.info("Rate limit (%s): %d calls left this hour, pausing %.0f min",
                    lim._info, free, wait / 60)
        time.sleep(wait)


def _save(frames: list[pd.DataFrame], path, label: str) -> None:
    if frames:
        df = pd.concat(frames, ignore_index=True)
        df.to_parquet(path, index=False)
        logger.info("Saved %d %s rows -> %s", len(df), label, path)


def fetch_seasons(seasons: list[int], sleep_between_calls: float = 1.0) -> None:
    all_race_results = []
    all_quali_results = []
    missing = []  # completed sessions that came back empty: reported loudly at the end
    today = pd.Timestamp.today().normalize()

    for season in seasons:
        wait_for_rate_limit_budget()
        schedule = get_season_schedule(season)
        logger.info("Season %s: %d events found", season, len(schedule))

        for _, event in schedule.iterrows():
            round_number = int(event["RoundNumber"])
            event_name = event["EventName"]
            if pd.Timestamp(event["EventDate"]) > today:
                logger.info("  [skip]  %s %s: not run yet", season, event_name)
                continue

            wait_for_rate_limit_budget()
            race_df = fetch_race_results(season, round_number, event_name)
            if race_df is not None:
                all_race_results.append(race_df)
                logger.info("  [race]  %s %s: %d drivers", season, event_name, len(race_df))
            else:
                missing.append(f"{season} R{round_number} {event_name} (race)")
            time.sleep(sleep_between_calls)

            wait_for_rate_limit_budget()
            quali_df = fetch_qualifying_results(season, round_number, event_name)
            if quali_df is not None:
                all_quali_results.append(quali_df)
                logger.info("  [quali] %s %s: %d drivers", season, event_name, len(quali_df))
            else:
                missing.append(f"{season} R{round_number} {event_name} (quali)")
            time.sleep(sleep_between_calls)

        # Save after every season: a crash later on no longer throws away
        # everything collected so far.
        _save(all_race_results, RAW_RESULTS_FILE, "race result")
        _save(all_quali_results, RAW_QUALI_FILE, "qualifying")

    if not all_race_results:
        logger.warning("No race results collected.")
    if missing:
        logger.warning("%d completed sessions returned NO data (re-run to retry; cached "
                       "sessions are free): %s", len(missing), "; ".join(missing))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest F1 race/quali data via FastF1")
    parser.add_argument(
        "--seasons", nargs="+", type=int, default=[2022, 2023, 2024, 2025],
        help="Seasons to pull, e.g. --seasons 2022 2023 2024 2025",
    )
    parser.add_argument(
        "--sleep", type=float, default=1.0,
        help="Seconds to sleep between API calls (be polite to the upstream API)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    fetch_seasons(args.seasons, sleep_between_calls=args.sleep)
