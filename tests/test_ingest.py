"""
Tests for ingestion's rate-limit pacing. FastF1 silently drops data from a
session if its 500 calls/hour cap is hit mid-load, so ingestion must pause
BEFORE the cap is reached. No network: the limiter and sleep are faked.
"""
import collections
import time

import fastf1
import pytest

from src.ingest import fetch_fastf1_data as ingest


class FakeLimiter:
    def __init__(self, calls_ago_seconds: list[float], maxlen: int = 500, interval: float = 3600):
        now = time.time()
        self._timestamps = collections.deque((now - s for s in sorted(calls_ago_seconds, reverse=True)),
                                             maxlen=maxlen)
        self._interval = interval
        self._info = "fake: 500 calls/h"


@pytest.fixture
def sleeps(monkeypatch):
    slept = []
    monkeypatch.setattr(ingest.time, "sleep", lambda s: slept.append(s))
    return slept


def _install(monkeypatch, limiter):
    monkeypatch.setattr(fastf1.req._SessionWithRateLimiting, "_RATE_LIMITS", {"any": [limiter]})


def test_no_pause_when_budget_is_plentiful(monkeypatch, sleeps):
    _install(monkeypatch, FakeLimiter([10.0] * 100))
    ingest.wait_for_rate_limit_budget(headroom=40)
    assert sleeps == []


def test_pauses_until_oldest_calls_expire_when_near_cap(monkeypatch, sleeps):
    # 480 calls in the window -> 20 free < 40 headroom. Oldest call was 3000s ago,
    # so we must wait for the 20 oldest to expire: ~600s from now.
    _install(monkeypatch, FakeLimiter([3000.0] * 20 + [100.0] * 460))
    ingest.wait_for_rate_limit_budget(headroom=40)
    assert len(sleeps) == 1
    assert 595 <= sleeps[0] <= 605


def test_calls_older_than_window_do_not_count(monkeypatch, sleeps):
    _install(monkeypatch, FakeLimiter([4000.0] * 480 + [10.0] * 10))
    ingest.wait_for_rate_limit_budget(headroom=40)
    assert sleeps == []


def test_missing_internal_api_is_a_no_op(monkeypatch, sleeps):
    monkeypatch.delattr(fastf1.req._SessionWithRateLimiting, "_RATE_LIMITS")
    ingest.wait_for_rate_limit_budget()
    assert sleeps == []
