"""Étape 3 : simulate.py envoie ses essais à l'API."""
import sys

import simulate


def test_simulation_complete(api, monkeypatch):
    def call(method, path, **kwargs):
        response = api.http.request(method, path, headers=api.key, **kwargs)
        assert response.is_success, f"{method} {path} : {response.status_code} {response.text}"
        return response.json()

    monkeypatch.setattr(simulate, "call", call)
    monkeypatch.setattr(sys, "argv", ["simulate.py", "--trials", "4"])
    simulate.main()

    runs = api.get("/runs").json()
    assert len(runs) == 4
    for run in runs:
        assert 0.5 < run["score"] <= 1
        assert {"roc_auc", "f1"} <= set(run["metrics"])
        assert run["params"] and "algorithm" not in run["params"]
        assert run["duration_s"] > 0
    assert api.get("/simulations").json()[0]["status"] == "completed"
    assert len(api.get("/summary").json()["production"]) == 1
