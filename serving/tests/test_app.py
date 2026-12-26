import numpy as np
from fastapi.testclient import TestClient

from app.main import app, state

SAMPLE = {"sepal_length": 6.5, "sepal_width": 3.0, "petal_length": 5.5, "petal_width": 2.0}


class StubModel:
    def predict(self, X):
        return np.array([2] * len(X))


def test_healthz_without_model():
    state.clear()
    r = TestClient(app).get("/healthz")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is False


def test_predict_returns_class_name():
    state["model"] = StubModel()
    r = TestClient(app).post("/predict", json=SAMPLE)
    assert r.status_code == 200
    assert r.json() == {"class_index": 2, "class_name": "virginica"}


def test_predict_rejects_bad_input():
    state["model"] = StubModel()
    r = TestClient(app).post("/predict", json={"sepal_length": -1})
    assert r.status_code == 422


def test_predict_without_model_returns_503():
    state.clear()
    r = TestClient(app).post("/predict", json=SAMPLE)
    assert r.status_code == 503
