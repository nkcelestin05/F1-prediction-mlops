"""
Tests for prediction drift monitoring. The statistics are checked on synthetic
distributions with known answers; the MLflow logging is checked end to end
against a throwaway tracking directory.
"""
import mlflow
import numpy as np
import pytest

from src.monitoring.drift import (
    DRIFT_EXPERIMENT,
    compute_drift_report,
    drift_status,
    log_race_drift,
    psi,
)


@pytest.fixture
def reference() -> np.ndarray:
    # Shaped like real podium probabilities: most drivers low, a few high.
    rng = np.random.default_rng(0)
    return rng.beta(0.6, 3.0, size=2000)


def test_psi_is_near_zero_for_same_distribution(reference):
    rng = np.random.default_rng(1)
    same = rng.beta(0.6, 3.0, size=2000)
    assert psi(reference, same) < 0.02


def test_psi_flags_large_shift(reference):
    shifted = np.clip(reference + 0.4, 0, 1)  # every driver suddenly "a podium contender"
    assert psi(reference, shifted) > 0.25


def test_psi_handles_values_outside_reference_range(reference):
    # Values above the reference max must still be counted, not dropped.
    assert np.isfinite(psi(reference, np.full(20, 0.999)))


def test_psi_rejects_empty_input(reference):
    with pytest.raises(ValueError):
        psi(reference, np.array([]))


@pytest.mark.parametrize("value,expected", [(0.05, "stable"), (0.15, "moderate"), (0.4, "significant")])
def test_drift_status_thresholds(value, expected):
    assert drift_status(value) == expected


def test_report_contains_expected_fields(reference):
    current = reference[:20]
    report = compute_drift_report(reference, current)
    assert report["n_drivers"] == 20
    assert report["sum_proba"] == pytest.approx(current.sum())
    assert 0.0 <= report["ks_pvalue"] <= 1.0
    assert report["status"] in {"stable", "moderate", "significant"}


def test_log_race_drift_writes_mlflow_run(reference, tmp_path):
    previous_uri = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(tmp_path.as_uri())
    try:
        log_race_drift(reference[:20], 2025, 3, "Japanese Grand Prix",
                       reference=reference, reference_meta={"training_run_id": "abc123"})

        runs = mlflow.search_runs(experiment_names=[DRIFT_EXPERIMENT])
        assert len(runs) == 1
        run = runs.iloc[0]
        assert run["tags.event_name"] == "Japanese Grand Prix"
        assert run["tags.training_run_id"] == "abc123"
        assert "metrics.psi" in runs.columns
        assert "metrics.ks_statistic" in runs.columns
    finally:
        mlflow.set_tracking_uri(previous_uri)
