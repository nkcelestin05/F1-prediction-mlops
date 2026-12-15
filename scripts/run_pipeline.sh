#!/usr/bin/env bash
# Run the full pipeline end-to-end: ingest -> features -> train -> evaluate.
# Usage: bash scripts/run_pipeline.sh [seasons...]
# Example: bash scripts/run_pipeline.sh 2022 2023 2024 2025

set -euo pipefail

SEASONS="${*:-2022 2023 2024 2025}"

echo "=== [1/4] Ingesting FastF1 data for seasons: ${SEASONS} ==="
python -m src.ingest.fetch_fastf1_data --seasons ${SEASONS}

echo "=== [2/4] Building feature table ==="
python -m src.features.build_features

echo "=== [3/4] Training model (MLflow tracked) ==="
python -m src.models.train

echo "=== [4/4] Backtesting on holdout season ==="
python -m src.models.evaluate

echo "=== Pipeline complete. Model saved to models/model.pkl ==="
echo "Run 'mlflow ui' to inspect experiment runs, or 'uvicorn src.serving.app:app --reload' to serve."
