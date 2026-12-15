"""
Standalone smoke test for the FastF1 connection — run this FIRST, before the
full pipeline, to isolate "is FastF1/the network broken" from "is my own
ingestion code broken."

This deliberately uses a KNOWN COMPLETE past race (2023 Bahrain GP, round 1)
so there's no ambiguity about whether data should exist.

Usage:
    python scripts/test_fastf1_connection.py
"""
from pathlib import Path

import fastf1
from fastf1.core import DataNotLoadedError

CACHE_DIR = "fastf1_cache"


def main() -> None:
    print("1. Enabling local cache...")
    # FastF1 refuses to create the cache folder itself, so make sure it exists.
    Path(CACHE_DIR).mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(CACHE_DIR)
    print(f"   OK — cache dir: {CACHE_DIR}")

    print("\n2. Fetching 2023 season schedule...")
    schedule = fastf1.get_event_schedule(2023, include_testing=False)
    print(f"   OK — {len(schedule)} events found. First: {schedule.iloc[0]['EventName']}")

    print("\n3. Loading 2023 Bahrain GP (round 1) race session...")
    session = fastf1.get_session(2023, 1, "R")
    session.load(laps=False, telemetry=False, weather=True, messages=False)
    print(f"   OK — session loaded: {session.event['EventName']} {session.name}")

    print("\n4. Inspecting session.results schema...")
    results = session.results
    if results is None or results.empty:
        raise SystemExit(
            "   FAIL — session loaded but returned 0 result rows. Neither the F1 live-timing "
            "API nor the Ergast/Jolpica fallback served data (check the WARNING log lines above)."
        )
    print(f"   OK — {len(results)} rows, columns: {list(results.columns)}")
    print("\n   First 3 rows:")
    print(results[["Abbreviation", "TeamName", "GridPosition", "Position", "Points"]].head(3).to_string())

    print("\n5. Checking weather data...")
    # Weather only comes from the F1 live-timing API (no Ergast fallback), so it can be
    # missing even when results loaded fine. Treat that as a warning, not a failure.
    try:
        weather = session.weather_data
    except DataNotLoadedError:
        weather = None
    if weather is not None and not weather.empty:
        print(f"   OK — {len(weather)} weather samples, avg air temp: {weather['AirTemp'].mean():.1f}C")
    else:
        print("   WARNING — no weather data (F1 live-timing API unavailable); "
              "weather features will be missing (NaN)")

    print("\n6. Loading qualifying session for the same event...")
    quali = fastf1.get_session(2023, 1, "Q")
    quali.load(laps=False, telemetry=False, weather=False, messages=False)
    quali_results = quali.results
    if quali_results is None or quali_results.empty:
        raise SystemExit("   FAIL — qualifying session returned 0 rows")
    print(f"   OK — {len(quali_results)} qualifying rows, "
          f"Q1 non-null: {quali_results['Q1'].notna().sum()}")

    print("\n✅ All checks passed. FastF1 is working correctly in this environment.")
    print("   You can now run: python -m src.ingest.fetch_fastf1_data --seasons 2022 2023 2024 2025")


if __name__ == "__main__":
    main()
