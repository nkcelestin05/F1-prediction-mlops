"""
Central configuration: paths, constants, and shared settings.
Keeping this in one place means every script (ingest, features, train,
serve) agrees on where data lives — no hardcoded paths scattered around.
"""
from pathlib import Path

# --- Paths -------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
FASTF1_CACHE_DIR = ROOT_DIR / "fastf1_cache"

for d in (RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, FASTF1_CACHE_DIR):
    d.mkdir(parents=True, exist_ok=True)

# --- Data files ----------------------------------------------------------
RAW_RESULTS_FILE = RAW_DATA_DIR / "race_results.parquet"
RAW_QUALI_FILE = RAW_DATA_DIR / "qualifying_results.parquet"
FEATURES_FILE = PROCESSED_DATA_DIR / "features.parquet"
MODEL_FILE = MODELS_DIR / "model.pkl"          # classifier: probabilities, used for serving
RANKER_FILE = MODELS_DIR / "ranker.pkl"        # lambdarank: per-race ordering, compared in evaluate.py
# Training-set predicted probabilities: the reference distribution for drift monitoring
REFERENCE_PREDICTIONS_FILE = MODELS_DIR / "reference_predictions.npy"
REFERENCE_META_FILE = MODELS_DIR / "reference_predictions.json"

# --- Modeling constants --------------------------------------------------
# Target: did the driver finish on the podium (top 3)?
TARGET_COL = "podium"

# Rolling window (races) used for "recent form" features
FORM_WINDOW = 5

# Train on all seasons except the most recent, which is held out for backtesting
DEFAULT_SEASONS = [2022, 2023, 2024, 2025]
HOLDOUT_SEASON = 2025

RANDOM_SEED = 42
