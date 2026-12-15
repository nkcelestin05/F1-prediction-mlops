"""
FastAPI inference service for the F1 podium prediction model.

Run locally:
    uvicorn src.serving.app:app --reload

Or via Docker (see Dockerfile) — this is the same app, just containerized.
"""
import logging
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.utils.config import MODEL_FILE
from src.models.train import NUMERIC_COLS, CATEGORICAL_COLS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

model_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if MODEL_FILE.exists():
        model_state["model"] = joblib.load(MODEL_FILE)
        logger.info("Model loaded from %s", MODEL_FILE)
    else:
        logger.warning("No trained model found at %s — /predict will 503 until trained.", MODEL_FILE)
        model_state["model"] = None
    yield
    model_state.clear()


app = FastAPI(
    title="F1 Podium Prediction API",
    description="Predicts the probability that a driver finishes on the podium (top 3) in a given race.",
    version="0.1.0",
    lifespan=lifespan,
)


class PredictionRequest(BaseModel):
    team_name: str = Field(..., description="Constructor/team name, e.g. 'Red Bull Racing'")
    event_name: str = Field(..., description="Grand Prix name, e.g. 'Monaco Grand Prix'")
    grid_position: float = Field(..., ge=1, le=24)
    quali_position: float = Field(..., ge=1, le=24)
    driver_avg_finish_last_n: float = Field(..., description="Driver's avg finish over last N races")
    driver_avg_points_last_n: float = 0.0
    driver_podiums_last_n: float = 0.0
    team_avg_points_last_n: float = 0.0
    driver_track_avg_finish: float = Field(..., description="Driver's historical avg finish at this track")
    season_points_before_race: float = 0.0
    air_temp: float = 25.0
    track_temp: float = 35.0
    rainfall: bool = False


class PredictionResponse(BaseModel):
    podium_probability: float
    model_version: str = "baseline-lightgbm-v1"


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model_state.get("model") is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(req: PredictionRequest):
    model = model_state.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Model not trained/loaded yet.")

    row = {
        "GridPosition": req.grid_position,
        "quali_position": req.quali_position,
        "grid_vs_quali_delta": req.grid_position - req.quali_position,
        "driver_avg_finish_last_n": req.driver_avg_finish_last_n,
        "driver_avg_points_last_n": req.driver_avg_points_last_n,
        "driver_podiums_last_n": req.driver_podiums_last_n,
        "team_avg_points_last_n": req.team_avg_points_last_n,
        "driver_track_avg_finish": req.driver_track_avg_finish,
        "season_points_before_race": req.season_points_before_race,
        "air_temp": req.air_temp,
        "track_temp": req.track_temp,
        "rainfall": int(req.rainfall),
        "TeamName": req.team_name,
        "event_name": req.event_name,
    }
    X = pd.DataFrame([row])
    for col in CATEGORICAL_COLS:
        X[col] = X[col].astype("category")
    X = X[NUMERIC_COLS + CATEGORICAL_COLS]

    proba = float(model.predict_proba(X)[:, 1][0])
    return PredictionResponse(podium_probability=round(proba, 4))
