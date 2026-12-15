"""
Tests for the dashboard's next-race lookup and a headless smoke test of the
Streamlit app (no network, no trained model needed).
"""
from datetime import date

import pandas as pd
import pytest

from src.models.predict_upcoming import find_next_race


def _calendar(rows):
    return pd.DataFrame(rows, columns=["RoundNumber", "EventName", "EventDate"])


CAL_2026 = _calendar([
    (1, "Australian Grand Prix", "2026-03-08"),
    (24, "Abu Dhabi Grand Prix", "2026-12-06"),
])
CAL_2027 = _calendar([
    (1, "Australian Grand Prix", "2027-03-14"),
])


def test_next_race_within_current_season():
    loader = {2026: CAL_2026, 2027: CAL_2027}.get
    nxt = find_next_race(date(2026, 11, 30), loader)
    assert (nxt["season"], nxt["round"], nxt["event_name"]) == (2026, 24, "Abu Dhabi Grand Prix")


def test_race_day_itself_counts_as_next():
    nxt = find_next_race(date(2026, 12, 6), {2026: CAL_2026, 2027: CAL_2027}.get)
    assert nxt["round"] == 24


def test_after_season_end_rolls_to_next_year():
    nxt = find_next_race(date(2026, 12, 9), {2026: CAL_2026, 2027: CAL_2027}.get)
    assert (nxt["season"], nxt["round"]) == (2027, 1)


def test_returns_none_when_next_calendar_unpublished():
    def loader(year):
        if year == 2026:
            return CAL_2026
        raise ValueError("calendar not available")
    assert find_next_race(date(2026, 12, 9), loader) is None


def test_dashboard_renders_without_model(tmp_path, monkeypatch):
    """With no trained model the app must still load and explain what to run."""
    from streamlit.testing.v1 import AppTest
    import src.utils.config as config

    # The app imports MODEL_FILE from the already-loaded config module, so this patch applies.
    monkeypatch.setattr(config, "MODEL_FILE", tmp_path / "missing.pkl")
    at = AppTest.from_file("../src/dashboard/app.py", default_timeout=60)
    at.run()
    assert not at.exception
    assert at.title[0].value == "F1 podium predictor"
    warnings = " ".join(w.value for w in at.warning)
    assert "train" in warnings


def test_dashboard_renders_predictions_and_backtest(tmp_path, monkeypatch):
    """Feed canned results through the real chart code (no network, no model)."""
    from streamlit.testing.v1 import AppTest
    import src.models.evaluate as evaluate
    import src.models.predict_upcoming as predict_upcoming
    import src.utils.config as config

    fake_model = tmp_path / "model.pkl"
    fake_model.write_bytes(b"")
    monkeypatch.setattr(config, "MODEL_FILE", fake_model)

    preds = pd.DataFrame({
        "Abbreviation": ["VER", "NOR", "LEC"], "TeamName": ["Red Bull", "McLaren", "Ferrari"],
        "GridPosition": [1.0, 2.0, 3.0], "podium_probability": [0.81, 0.64, 0.42],
    }, index=[1, 2, 3])
    summary = pd.DataFrame({
        "scorer": ["classifier", "ranker", "grid baseline"],
        "top3_hit_rate": [0.62, 0.65, 0.58], "avg_correct_picks": [1.86, 1.95, 1.74],
        "all_3_correct": [0.2, 0.25, 0.15], "roc_auc": [0.9, 0.88, 0.87],
    })
    races = pd.DataFrame({
        "season": [2025, 2025], "round": [1, 2], "event_name": ["GP 1", "GP 2"],
        "actual_podium": ["A, B, C", "A, D, E"],
        "classifier": [2, 1], "ranker": [3, 1], "grid baseline": [2, 0],
    })
    monkeypatch.setattr(predict_upcoming, "find_next_race",
                        lambda today=None: {"season": 2027, "round": 1,
                                            "event_name": "Australian Grand Prix",
                                            "race_date": date(2027, 3, 14)})
    monkeypatch.setattr(predict_upcoming, "predict_upcoming", lambda *a, **k: preds.copy())
    monkeypatch.setattr(evaluate, "backtest", lambda: (summary.copy(), races.copy()))

    at = AppTest.from_file("../src/dashboard/app.py", default_timeout=60)
    at.run()
    assert not at.exception
    assert "Australian Grand Prix" in at.subheader[0].value
    metric_values = [m.value for m in at.metric]
    assert metric_values == ["62.0%", "65.0%", "58.0%"]
    assert len(at.get("vega_lite_chart")) == 2  # predictions chart + per-race chart
