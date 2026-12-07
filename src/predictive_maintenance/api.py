"""API de inferência.

Uso local:
    uvicorn predictive_maintenance.api:app --app-dir src --reload
Documentação interativa: http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from . import __version__
from .predict import FailurePredictor
from .train import MODEL_PATH

MAX_BATCH = 1000


class Reading(BaseModel):
    """Uma leitura de sensores da máquina. Os limites barram valores fisicamente absurdos."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "type": "L",
                "air_temp_k": 298.9,
                "process_temp_k": 309.1,
                "rotational_speed_rpm": 2861,
                "torque_nm": 4.6,
                "tool_wear_min": 143,
            }
        }
    )

    type: Literal["L", "M", "H"] = Field(description="Qualidade do produto: L, M ou H")
    air_temp_k: float = Field(ge=250, le=350, description="Temperatura do ar (K)")
    process_temp_k: float = Field(ge=250, le=370, description="Temperatura do processo (K)")
    rotational_speed_rpm: float = Field(gt=0, le=5000, description="Rotação (rpm)")
    torque_nm: float = Field(ge=0, le=150, description="Torque (Nm)")
    tool_wear_min: float = Field(ge=0, le=400, description="Desgaste da ferramenta (min)")


class PredictionOut(BaseModel):
    failure_probability: float = Field(description="Probabilidade estimada de falha (0 a 1)")
    alert: bool = Field(description="True quando a probabilidade passa do limiar do modelo")
    threshold: float
    model_version: str


class BatchIn(BaseModel):
    readings: list[Reading] = Field(min_length=1, max_length=MAX_BATCH)


class BatchOut(BaseModel):
    predictions: list[PredictionOut]


state: dict[str, FailurePredictor] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = os.getenv("MODEL_PATH", str(MODEL_PATH))
    state["predictor"] = FailurePredictor.load(path)
    yield
    state.clear()


app = FastAPI(
    title="Manutenção preditiva",
    description="Estima a probabilidade de falha de uma máquina a partir das leituras dos "
    "sensores (modelo treinado na base AI4I 2020).",
    version=__version__,
    lifespan=lifespan,
)


def _predictor() -> FailurePredictor:
    predictor = state.get("predictor")
    if predictor is None:
        raise HTTPException(status_code=503, detail="Modelo não carregado")
    return predictor


def _run(readings: list[Reading]) -> list[PredictionOut]:
    predictor = _predictor()
    frame = pd.DataFrame([r.model_dump() for r in readings])
    return [
        PredictionOut(
            failure_probability=round(p.failure_probability, 4),
            alert=p.alert,
            threshold=predictor.threshold,
            model_version=predictor.version,
        )
        for p in predictor.predict(frame)
    ]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": "predictor" in state}


@app.get("/model")
def model_info() -> dict:
    predictor = _predictor()
    return {
        "model": predictor.model_name,
        "version": predictor.version,
        "threshold": predictor.threshold,
        "inputs": predictor.input_columns,
    }


@app.post("/predict", response_model=PredictionOut)
def predict(reading: Reading) -> PredictionOut:
    return _run([reading])[0]


@app.post("/predict/batch", response_model=BatchOut)
def predict_batch(batch: BatchIn) -> BatchOut:
    return BatchOut(predictions=_run(batch.readings))
