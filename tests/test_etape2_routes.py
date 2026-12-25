"""Étape 2 : la clé API et les routes."""
import pytest

DB = {"name": "d", "kind": "csv", "uri": "d.csv"}


def test_2_1_cle_api(api):
    assert api.http.post("/databases", json=DB).status_code == 401
    assert api.http.post("/databases", json=DB, headers={"X-API-Key": "faux"}).status_code == 401
    assert api.post("/databases", DB).status_code == 201


def test_2_1_serveur_sans_cle(api, monkeypatch):
    monkeypatch.delenv("API_KEY")
    assert api.post("/databases", DB).status_code == 503


def test_2_2_creer_et_lire_une_simulation(api):
    sim = api.simulation()
    body = api.get(f"/simulations/{sim}").json()
    assert body["status"] == "running" and body["metric"] == "auc"
    assert api.get("/simulations/999").status_code == 404
    unknown = {"name": "s", "database_id": 999, "task": "classification", "metric": "auc"}
    assert api.post("/simulations", unknown).status_code == 404


def test_2_2_lister_les_simulations(api):
    first, second = api.simulation(), api.simulation(name="d2")
    api.patch(f"/simulations/{first}", {"status": "completed"})
    assert [x["id"] for x in api.get("/simulations").json()] == [second, first]
    assert [x["id"] for x in api.get("/simulations?status=completed").json()] == [first]
    assert [x["id"] for x in api.get("/simulations?limit=1&offset=1").json()] == [first]


def test_2_3_changer_le_statut(api):
    sim = api.simulation()
    assert api.patch(f"/simulations/{sim}", {"status": "completed"}).json()["finished_at"]
    assert api.patch(f"/simulations/{sim}", {"status": "running"}).json()["finished_at"] is None


def test_2_4_creer_un_run(api):
    sim = api.simulation()
    run = api.run(sim, 0.8)
    assert api.get(f"/runs/{run}").json()["simulation_id"] == sim
    assert api.post("/simulations/999/runs", {"algorithm": "lr", "score": 1}).status_code == 404
    api.patch(f"/simulations/{sim}", {"status": "completed"})
    assert api.post(f"/simulations/{sim}/runs", {"algorithm": "lr", "score": 1}).status_code == 409


def test_2_5_filtrer_et_trier_les_runs(api):
    sim, other = api.simulation(), api.simulation(name="d2")
    api.run(sim, 0.7, "lr"), api.run(sim, 0.9, "rf"), api.run(sim, 0.8, "lr"), api.run(other, 0.1)
    api.created(f"/simulations/{sim}/runs", {"algorithm": "rf", "status": "failed"})

    def scores(query):
        return [x["score"] for x in api.get(f"/runs?simulation_id={sim}&{query}").json()]

    assert scores("sort=score_desc") == [0.9, 0.8, 0.7]
    assert scores("sort=score_asc&limit=2") == [0.7, 0.8]
    assert scores("algorithm=lr") == [0.8, 0.7]


@pytest.mark.parametrize("direction,expected", [("maximize", 0.9), ("minimize", 0.7)])
def test_2_6_meilleur_run(api, direction, expected):
    sim = api.simulation(direction)
    assert api.get(f"/simulations/{sim}/best-run").status_code == 404
    api.created(f"/simulations/{sim}/runs", {"algorithm": "lr", "status": "failed", "score": 0.0})
    api.created(f"/simulations/{sim}/runs", {"algorithm": "lr", "status": "failed", "score": 1.0})
    for score in (0.7, 0.9, 0.8):
        api.run(sim, score)
    assert api.get(f"/simulations/{sim}/best-run").json()["score"] == expected


def test_2_7_mettre_en_production(api):
    run = api.run(api.simulation(), 0.9)
    first, second = api.upload(run).json()["id"], api.upload(run).json()["id"]
    assert api.post(f"/models/{first}/deploy").json()["stage"] == "production"
    assert api.post(f"/models/{second}/deploy").json()["stage"] == "production"
    assert api.get(f"/models/{first}").json()["stage"] == "archived"
    assert api.get("/summary").json()["production"] == [{"model_id": second, "name": "m"}]


def test_2_8_predire(api):
    model = api.upload(api.run(api.simulation(), 0.9)).json()["id"]
    path = f"/models/{model}/predict"
    rows = {"rows": [{"b": 3, "a": 3}, {"a": 0, "b": 0}]}
    assert api.post(path, rows).status_code == 409
    api.post(f"/models/{model}/deploy")
    body = api.post(path, rows).json()
    assert body["predictions"] == [1, 0]
    assert len(body["probabilities"]) == 2
    # L'ordre des clés JSON ne doit rien changer.
    direct = api.post(path, {"rows": [{"a": 0, "b": 3}]}).json()["probabilities"]
    swapped = api.post(path, {"rows": [{"b": 3, "a": 0}]}).json()["probabilities"]
    assert direct == swapped
    assert api.post(path, {"rows": [{"a": 1}]}).status_code == 422
