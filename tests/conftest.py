"""Préparation commune : base SQLite temporaire et client HTTP de test."""
import json
import os
import tempfile

os.environ.setdefault("DATABASE_URL", f"sqlite:///{tempfile.mkdtemp()}/test.db")
os.environ["API_KEY"] = "test"

import numpy as np
import pytest
from fastapi.testclient import TestClient
from skl2onnx import to_onnx
from sklearn.linear_model import LogisticRegression

from app.database import Base, engine
from app.main import app, load_session


class Api:
    """Client de test avec quelques raccourcis pour créer des objets."""

    def __init__(self, client):
        self.http = client
        self.key = {"X-API-Key": "test"}

    def get(self, path):
        return self.http.get(path)

    def post(self, path, body=None):
        return self.http.post(path, json=body, headers=self.key)

    def patch(self, path, body):
        return self.http.patch(path, json=body, headers=self.key)

    def created(self, path, body):
        response = self.post(path, body)
        assert response.status_code == 201, f"POST {path} : {response.status_code} {response.text}"
        return response.json()["id"]

    def database(self, name="d"):
        return self.created("/databases", {"name": name, "kind": "csv", "uri": "d.csv"})

    def simulation(self, direction="maximize", name="d"):
        return self.created("/simulations", {
            "name": "s", "database_id": self.database(name), "task": "classification",
            "metric": "auc", "direction": direction})

    def run(self, simulation, score, algorithm="lr"):
        return self.created(f"/simulations/{simulation}/runs", {"algorithm": algorithm, "score": score})

    def upload(self, run, features=("a", "b")):
        X = np.array([[0, 0], [1, 1], [0, 1], [3, 3]], dtype=np.float32)
        onnx = to_onnx(LogisticRegression().fit(X, [0, 1, 0, 1]), X[:1], options={"zipmap": False})
        return self.http.post(
            f"/runs/{run}/model", headers=self.key,
            data={"name": "m", "features": json.dumps(features)},
            files={"file": ("m.onnx", onnx.SerializeToString())})


@pytest.fixture
def api():
    Base.metadata.drop_all(engine)
    load_session.cache_clear()  # les identifiants repartent de 1 à chaque test
    with TestClient(app) as client:
        yield Api(client)
