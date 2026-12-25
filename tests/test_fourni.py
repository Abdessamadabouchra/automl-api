"""Code fourni : ces comportements dépendent de vos étapes 1 et 2."""


def test_source_sans_mot_de_passe_ni_doublon(api):
    body = {"name": "d", "kind": "postgresql", "uri": "postgresql://u:secret@h/db"}
    assert api.post("/databases", body).status_code == 422
    body["uri"] = "postgresql://h/db"
    assert api.post("/databases", body).status_code == 201
    assert api.post("/databases", body).status_code == 409


def test_modele_invalide(api):
    run = api.run(api.simulation(), 0.9)
    assert api.upload(run, ["a"]).status_code == 422
    bad = api.http.post(f"/runs/{run}/model", headers=api.key, data={"name": "m", "features": '["a"]'},
                        files={"file": ("m.onnx", b"non")})
    assert bad.status_code == 422


def test_etat_de_la_base(api):
    api.simulation()
    info = api.get("/system/database").json()
    assert info["status"] == "connected"
    assert info["tables"] == {"databases": 1, "simulations": 1, "runs": 0, "models": 0}
