"""FastAPI service: assign a zone's hourly demand profile to a mobility type.

Run locally:  uvicorn api.main:app --reload      (from the repository root)
Docs:         http://localhost:8000/docs
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Annotated

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "mobility_model.joblib"))

Hourly = Annotated[list[float], Field(min_length=24, max_length=24)]


class ZoneProfile(BaseModel):
    """Average pickups per hour (00..23) on a typical weekday and a typical weekend day."""

    model_config = ConfigDict(json_schema_extra={"example": {
        "zone_id": 161,
        "weekday_hourly": [30, 15, 8, 6, 8, 20, 60, 110, 150, 120, 100, 105, 115, 110, 120, 140, 180, 230,
                           260, 240, 210, 190, 150, 90],
        "weekend_hourly": [120, 90, 60, 35, 20, 15, 18, 30, 55, 80, 110, 130, 150, 160, 165, 170, 180, 190,
                           200, 190, 180, 175, 165, 140],
    }})

    zone_id: int | None = Field(None, ge=1, le=263, description="optional TLC taxi-zone id (for logging)")
    weekday_hourly: Hourly
    weekend_hourly: Hourly
    weekend_to_weekday_ratio: float | None = Field(
        None, gt=0, le=20, description="daily weekend/weekday volume; derived from the inputs if omitted")

    @field_validator("weekday_hourly", "weekend_hourly")
    @classmethod
    def non_negative_finite(cls, v: list[float]) -> list[float]:
        if any((x != x) or x < 0 or x == float("inf") for x in v):  # x != x catches NaN
            raise ValueError("hourly values must be finite and >= 0")
        if sum(v) <= 0:
            raise ValueError("hourly values must not all be zero")
        return v

    @model_validator(mode="after")
    def enough_volume(self):
        if sum(self.weekday_hourly) + sum(self.weekend_hourly) < 5:
            raise ValueError("profile has fewer than 5 pickups in total: too sparse to classify")
        return self


class Prediction(BaseModel):
    zone_id: int | None
    cluster_id: int
    mobility_type: str
    confidence: float
    margin: float
    out_of_distribution: bool
    probabilities: dict[str, float]
    model_version: str


class BatchRequest(BaseModel):
    profiles: list[ZoneProfile] = Field(min_length=1, max_length=500)


app = FastAPI(title="Hidden Districts - mobility type API", version="1.0.0",
              description="Assigns a taxi zone's hourly demand profile to one of five mobility types. "
                          "Types describe infrastructure-driven demand rhythms, not the people living in a zone.")
_state: dict = {}


def get_model():
    if "model" not in _state:
        if not MODEL_PATH.exists():
            raise HTTPException(503, f"model file not found: {MODEL_PATH.name}")
        _state["model"] = joblib.load(MODEL_PATH)
    return _state["model"]


@app.get("/health")
def health():
    try:
        m = get_model()
        return {"status": "ok", "model_loaded": True, "model_version": m.version, "mobility_types": m.names}
    except HTTPException as e:
        return {"status": "degraded", "model_loaded": False, "detail": e.detail}


@app.post("/predict", response_model=Prediction)
def predict(profile: ZoneProfile):
    m = get_model()
    r = m.predict(profile.weekday_hourly, profile.weekend_hourly, profile.weekend_to_weekday_ratio)
    return Prediction(zone_id=profile.zone_id, model_version=m.version,
                      **{k: r[k] for k in ("cluster_id", "mobility_type", "confidence", "margin",
                                           "out_of_distribution", "probabilities")})


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(req: BatchRequest):
    return [predict(p) for p in req.profiles]


@app.get("/model-info")
def model_info():
    m = get_model()
    return {"version": m.version, "k": m.k, "mobility_types": m.names, "trained_on": m.trained_on,
            "ood_threshold": m.ood_threshold}
