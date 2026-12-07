"""Treina de ponta a ponta na base sintética e testa a API em cima do artefato gerado."""

import json

import pytest
from fastapi.testclient import TestClient

from predictive_maintenance.predict import FailurePredictor
from predictive_maintenance.train import train


@pytest.fixture(scope="module")
def trained(synthetic_csv, tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    report = train(synthetic_csv, out_dir=out)
    return out, report


def test_training_writes_artifacts(trained):
    out, report = trained
    assert (out / "models" / "model.joblib").exists()
    saved = json.loads((out / "reports" / "metrics.json").read_text(encoding="utf-8"))
    assert saved["model"] == report["model"]
    for fig in ["model_comparison", "pr_curve", "confusion_matrix", "permutation_importance"]:
        assert (out / "reports" / "figures" / f"{fig}.png").exists()


def test_best_model_beats_baseline(trained):
    _, report = trained
    assert report["model"] != "baseline"
    scores = {row["model"]: row["pr_auc_mean"] for row in report["cv_comparison"]}
    assert scores[report["model"]] > scores["baseline"] + 0.3


def test_predictor_flags_power_failure(trained, healthy_reading, overpowered_reading):
    import pandas as pd

    out, _ = trained
    predictor = FailurePredictor.load(out / "models" / "model.joblib")
    healthy, overpowered = predictor.predict(pd.DataFrame([healthy_reading, overpowered_reading]))
    assert overpowered.failure_probability > healthy.failure_probability
    assert overpowered.alert and not healthy.alert


@pytest.fixture(scope="module")
def client(trained, monkeypatch_module):
    out, _ = trained
    monkeypatch_module.setenv("MODEL_PATH", str(out / "models" / "model.joblib"))
    from predictive_maintenance.api import app

    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_model_info(client):
    body = client.get("/model").json()
    assert 0 < body["threshold"] < 1
    assert "torque_nm" in body["inputs"]


def test_predict_single(client, overpowered_reading):
    r = client.post("/predict", json=overpowered_reading)
    assert r.status_code == 200
    body = r.json()
    assert body["alert"] is True
    assert 0 <= body["failure_probability"] <= 1


def test_predict_batch(client, healthy_reading, overpowered_reading):
    r = client.post("/predict/batch", json={"readings": [healthy_reading, overpowered_reading]})
    assert r.status_code == 200
    alerts = [p["alert"] for p in r.json()["predictions"]]
    assert alerts == [False, True]


@pytest.mark.parametrize(
    "field,value",
    [("type", "X"), ("torque_nm", -5), ("rotational_speed_rpm", 0), ("air_temp_k", 1000)],
)
def test_predict_rejects_invalid_input(client, healthy_reading, field, value):
    r = client.post("/predict", json={**healthy_reading, field: value})
    assert r.status_code == 422


def test_batch_rejects_empty(client):
    assert client.post("/predict/batch", json={"readings": []}).status_code == 422
