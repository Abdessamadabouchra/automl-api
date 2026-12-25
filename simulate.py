"""Mini-AutoML à lancer en local. Chaque essai est envoyé à l'API.

    docker compose run --rm simulation
    docker compose run --rm simulation python simulate.py --trials 50
"""
import argparse
import json
import os
import time

import optuna
import requests
from skl2onnx import to_onnx
from skl2onnx.common.data_types import FloatTensorType
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
http = requests.Session()
http.headers["X-API-Key"] = os.environ["API_KEY"]


def call(method, path, **kwargs):
    # 120 s : un service gratuit en veille met environ une minute à redémarrer.
    response = http.request(method, API_URL + path, timeout=120, **kwargs)
    if not response.ok:
        raise SystemExit(f"{method} {path} -> {response.status_code} : {response.text}")
    return response.json()


def build(params):
    """Construit un pipeline à partir d'un dictionnaire d'hyperparamètres."""
    p = dict(params)
    algorithm = p.pop("algorithm")
    if algorithm == "logistic_regression":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, **p))
    cls = {"random_forest": RandomForestClassifier, "extra_trees": ExtraTreesClassifier}[algorithm]
    return cls(random_state=42, n_jobs=-1, **p)


def suggest(trial):
    """Espace de recherche : choix de l'algorithme ET de ses hyperparamètres."""
    algorithm = trial.suggest_categorical(
        "algorithm", ["logistic_regression", "random_forest", "extra_trees"])
    if algorithm == "logistic_regression":
        trial.suggest_float("C", 1e-3, 1e2, log=True)
    else:
        trial.suggest_int("n_estimators", 50, 200, step=50)
        trial.suggest_int("max_depth", 3, 12)
        trial.suggest_int("min_samples_leaf", 1, 8)
    return trial.params


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=20)
    args = parser.parse_args()

    data = load_breast_cancer()
    features = [str(f) for f in data.feature_names]
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, stratify=data.target, random_state=42)

    # 1. Déclarer la source de données (réutilisée si elle existe déjà)
    found = call("GET", "/databases", params={"name": "breast_cancer"})
    database = found[0] if found else call("POST", "/databases", json={
        "name": "breast_cancer", "kind": "sklearn", "uri": "sklearn://breast_cancer",
        "n_rows": len(data.data), "n_columns": len(features), "target": "benign"})

    # 2. Ouvrir la simulation
    simulation = call("POST", "/simulations", json={
        "name": "cancer-optuna", "database_id": database["id"], "task": "classification",
        "engine": "optuna", "metric": "roc_auc", "direction": "maximize"})
    path = f"/simulations/{simulation['id']}"

    # 3. Lancer les essais : un essai = un run
    def objective(trial):
        params, start = suggest(trial), time.perf_counter()
        cv = cross_validate(build(params), X_train, y_train, cv=5, scoring=["roc_auc", "f1"])
        auc, f1 = float(cv["test_roc_auc"].mean()), float(cv["test_f1"].mean())
        call("POST", path + "/runs", json={
            "algorithm": params["algorithm"], "score": auc,
            "params": {k: v for k, v in params.items() if k != "algorithm"},
            "metrics": {"roc_auc": auc, "f1": f1},
            "duration_s": round(time.perf_counter() - start, 3)})
        return auc

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    try:
        study.optimize(objective, n_trials=args.trials)
    except BaseException:
        call("PATCH", path, json={"status": "failed"})
        raise
    call("PATCH", path, json={"status": "completed"})

    # 4. Réentraîner le meilleur run, puis l'évaluer une seule fois sur le jeu de test
    best = call("GET", path + "/best-run")
    model = build({"algorithm": best["algorithm"], **best["params"]}).fit(X_train, y_train)
    test_auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    print(f"Meilleur run : {best['id']} ({best['algorithm']})")
    print(f"AUC validation croisée : {best['score']:.4f} | AUC test : {test_auc:.4f}")

    # 5. Exporter en ONNX, enregistrer, déployer, prédire
    onnx = to_onnx(model, initial_types=[("X", FloatTensorType([None, len(features)]))],
                   options={"zipmap": False})
    registered = call("POST", f"/runs/{best['id']}/model",
                      data={"name": "cancer", "features": json.dumps(features)},
                      files={"file": ("model.onnx", onnx.SerializeToString())})
    call("POST", f"/models/{registered['id']}/deploy")
    rows = [dict(zip(features, map(float, row))) for row in X_test[:3]]
    result = call("POST", f"/models/{registered['id']}/predict", json={"rows": rows})
    print("Prédictions :", result["predictions"], "| attendu :", y_test[:3].tolist())


if __name__ == "__main__":
    main()
