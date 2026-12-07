"""Carrega o artefato treinado e faz previsões."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd

from .train import MODEL_PATH


@dataclass(frozen=True)
class Prediction:
    failure_probability: float
    alert: bool


class FailurePredictor:
    def __init__(self, artifact: dict):
        self.pipeline = artifact["pipeline"]
        self.threshold = float(artifact["threshold"])
        self.model_name = artifact["model_name"]
        self.version = artifact["version"]
        self.input_columns = artifact["input_columns"]

    @classmethod
    def load(cls, path: Path | str = MODEL_PATH) -> FailurePredictor:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"Modelo não encontrado em {path}. Rode `python -m predictive_maintenance.train`."
            )
        return cls(joblib.load(path))

    def predict(self, readings: pd.DataFrame) -> list[Prediction]:
        proba = self.pipeline.predict_proba(readings[self.input_columns])[:, 1]
        return [Prediction(float(p), bool(p >= self.threshold)) for p in proba]
