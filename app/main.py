"""API de suivi AutoML : databases, simulations, runs, models."""
import json
import os
import secrets
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Annotated, Literal

import numpy as np
import onnxruntime as ort
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import RedirectResponse
from fastapi.security import APIKeyHeader
from sqlalchemy import func, inspect, select, text, update
from sqlalchemy.orm import Session

from . import models as m
from . import schemas as s
from .database import Base, engine, get_db

MAX_MODEL_BYTES = 10 * 1024 * 1024


@asynccontextmanager
async def lifespan(_: FastAPI):
    Base.metadata.create_all(engine)
    yield


app = FastAPI(title="API de suivi AutoML", version="1.0.0", lifespan=lifespan)
DB = Annotated[Session, Depends(get_db)]
Limit = Annotated[int, Query(ge=1, le=200)]
Offset = Annotated[int, Query(ge=0)]


def check_key(key: Annotated[str | None, Depends(APIKeyHeader(name="X-API-Key", auto_error=False))]):
    expected = os.getenv("API_KEY")
    if not expected:
        raise HTTPException(503, "Variable API_KEY non configurée sur le serveur")
    if not key or not secrets.compare_digest(key.encode(), expected.encode()):
        raise HTTPException(401, "Clé API absente ou invalide")


WRITE = [Depends(check_key)]


def find(db: Session, table, id_: int):
    obj = db.get(table, id_)
    if obj is None:
        raise HTTPException(404, f"{table.__name__} {id_} introuvable")
    return obj


def save(db: Session, obj):
    db.add(obj)
    db.commit()
    return obj


@lru_cache(maxsize=4)
def load_session(model_id: int) -> ort.InferenceSession:
    with Session(engine) as db:
        return ort.InferenceSession(db.get(m.Model, model_id).artifact)


# ---------- Système ----------
@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse("/docs")


@app.get("/health", tags=["système"])
def health():
    return {"status": "ok"}


@app.get("/summary", tags=["système"])
def summary(db: DB):
    """Vue d'ensemble : nombre d'objets et modèles en production."""
    def count(table):
        return db.scalar(select(func.count()).select_from(table))

    production = db.scalars(select(m.Model).where(m.Model.stage == "production"))
    return {
        "databases": count(m.DataSource),
        "simulations": count(m.Simulation),
        "runs": count(m.Run),
        "models": count(m.Model),
        "production": [{"model_id": x.id, "name": x.name} for x in production],
    }


@app.get("/system/database", tags=["système"])
def system_database(db: DB):
    """État de la base interne de l'API : moteur, tables, nombre de lignes."""
    db.execute(text("SELECT 1"))
    existing = set(inspect(engine).get_table_names())
    return {
        "engine": engine.dialect.name,
        "status": "connected",
        "tables": {
            t.name: db.scalar(select(func.count()).select_from(t))
            for t in Base.metadata.sorted_tables if t.name in existing
        },
    }


# ---------- Databases : les sources de données ----------
@app.post("/databases", response_model=s.DatabaseOut, status_code=201, dependencies=WRITE, tags=["databases"])
def create_database(body: s.DatabaseIn, db: DB):
    if db.scalar(select(m.DataSource).where(m.DataSource.name == body.name)):
        raise HTTPException(409, "Une source porte déjà ce nom")
    return save(db, m.DataSource(**body.model_dump()))


@app.get("/databases", response_model=list[s.DatabaseOut], tags=["databases"])
def list_databases(db: DB, name: str | None = None, limit: Limit = 50, offset: Offset = 0):
    query = select(m.DataSource).order_by(m.DataSource.id)
    if name:
        query = query.where(m.DataSource.name == name)
    return db.scalars(query.limit(limit).offset(offset)).all()


@app.get("/databases/{database_id}", response_model=s.DatabaseOut, tags=["databases"])
def get_database(database_id: int, db: DB):
    return find(db, m.DataSource, database_id)


# ---------- Simulations ----------
@app.post("/simulations", response_model=s.SimulationOut, status_code=201, dependencies=WRITE, tags=["simulations"])
def create_simulation(body: s.SimulationIn, db: DB):
    find(db, m.DataSource, body.database_id)
    return save(db, m.Simulation(**body.model_dump()))


@app.get("/simulations", response_model=list[s.SimulationOut], tags=["simulations"])
def list_simulations(db: DB, status: str | None = None, limit: Limit = 50, offset: Offset = 0):
    query = select(m.Simulation).order_by(m.Simulation.id.desc())
    if status:
        query = query.where(m.Simulation.status == status)
    return db.scalars(query.limit(limit).offset(offset)).all()


@app.get("/simulations/{simulation_id}", response_model=s.SimulationOut, tags=["simulations"])
def get_simulation(simulation_id: int, db: DB):
    return find(db, m.Simulation, simulation_id)


@app.patch("/simulations/{simulation_id}", response_model=s.SimulationOut, dependencies=WRITE, tags=["simulations"])
def set_status(simulation_id: int, body: s.SimulationStatus, db: DB):
    simulation = find(db, m.Simulation, simulation_id)
    simulation.status = body.status
    simulation.finished_at = None if body.status == "running" else m.now()
    return save(db, simulation)


@app.get("/simulations/{simulation_id}/best-run", response_model=s.RunOut, tags=["simulations"])
def best_run(simulation_id: int, db: DB):
    simulation = find(db, m.Simulation, simulation_id)
    order = m.Run.score.desc() if simulation.direction == "maximize" else m.Run.score.asc()
    query = select(m.Run).where(m.Run.simulation_id == simulation_id, m.Run.status == "completed")
    run = db.scalar(query.order_by(order, m.Run.id).limit(1))
    if run is None:
        raise HTTPException(404, "Aucun run terminé pour cette simulation")
    return run


# ---------- Runs ----------
@app.post("/simulations/{simulation_id}/runs", response_model=s.RunOut, status_code=201, dependencies=WRITE, tags=["runs"])
def create_run(simulation_id: int, body: s.RunIn, db: DB):
    if find(db, m.Simulation, simulation_id).status != "running":
        raise HTTPException(409, "Cette simulation est terminée")
    return save(db, m.Run(simulation_id=simulation_id, **body.model_dump()))


@app.get("/runs", response_model=list[s.RunOut], tags=["runs"])
def list_runs(
    db: DB,
    simulation_id: int | None = None,
    algorithm: str | None = None,
    sort: Literal["recent", "score_desc", "score_asc"] = "recent",
    limit: Limit = 50,
    offset: Offset = 0,
):
    query = select(m.Run)
    if simulation_id is not None:
        query = query.where(m.Run.simulation_id == simulation_id)
    if algorithm:
        query = query.where(m.Run.algorithm == algorithm)
    if sort != "recent":
        query = query.where(m.Run.score.is_not(None))
    order = {"recent": m.Run.id.desc(), "score_desc": m.Run.score.desc(), "score_asc": m.Run.score.asc()}
    return db.scalars(query.order_by(order[sort], m.Run.id).limit(limit).offset(offset)).all()


@app.get("/runs/{run_id}", response_model=s.RunOut, tags=["runs"])
def get_run(run_id: int, db: DB):
    return find(db, m.Run, run_id)


# ---------- Models ----------
@app.post("/runs/{run_id}/model", response_model=s.ModelOut, status_code=201, dependencies=WRITE, tags=["models"])
def upload_model(
    run_id: int,
    db: DB,
    name: Annotated[str, Form(min_length=1, max_length=120)],
    features: Annotated[str, Form(description='Liste JSON ordonnée, ex. ["age", "revenu"]')],
    file: Annotated[UploadFile, File(description="Modèle au format ONNX")],
):
    find(db, m.Run, run_id)
    try:
        columns = json.loads(features)
    except json.JSONDecodeError:
        columns = None
    if not isinstance(columns, list) or not columns or not all(isinstance(c, str) for c in columns):
        raise HTTPException(422, "features doit être une liste JSON de noms de colonnes")
    content = file.file.read(MAX_MODEL_BYTES + 1)
    if len(content) > MAX_MODEL_BYTES:
        raise HTTPException(413, "Modèle trop volumineux (10 Mo maximum)")
    try:
        width = ort.InferenceSession(content).get_inputs()[0].shape[-1]
    except Exception:
        raise HTTPException(422, "Fichier ONNX invalide") from None
    if isinstance(width, int) and width != len(columns):
        raise HTTPException(422, f"Le modèle attend {width} variables, {len(columns)} déclarées")
    return save(db, m.Model(run_id=run_id, name=name, features=columns, size_bytes=len(content), artifact=content))


@app.get("/models", response_model=list[s.ModelOut], tags=["models"])
def list_models(db: DB, stage: str | None = None, limit: Limit = 50, offset: Offset = 0):
    query = select(m.Model).order_by(m.Model.id.desc())
    if stage:
        query = query.where(m.Model.stage == stage)
    return db.scalars(query.limit(limit).offset(offset)).all()


@app.get("/models/{model_id}", response_model=s.ModelOut, tags=["models"])
def get_model(model_id: int, db: DB):
    return find(db, m.Model, model_id)


@app.post("/models/{model_id}/deploy", response_model=s.ModelOut, dependencies=WRITE, tags=["models"])
def deploy_model(model_id: int, db: DB):
    """Passe le modèle en production et archive la version précédente du même nom."""
    model = find(db, m.Model, model_id)
    db.execute(
        update(m.Model)
        .where(m.Model.name == model.name, m.Model.stage == "production", m.Model.id != model_id)
        .values(stage="archived")
    )
    model.stage = "production"
    return save(db, model)


@app.post("/models/{model_id}/predict", tags=["models"])
def predict(model_id: int, body: s.PredictIn, db: DB):
    model = find(db, m.Model, model_id)
    if model.stage != "production":
        raise HTTPException(409, "Ce modèle n'est pas en production")
    for i, row in enumerate(body.rows):
        if set(row) != set(model.features):
            raise HTTPException(422, f"Ligne {i} : variables attendues {model.features}")
    x = np.array([[row[f] for f in model.features] for row in body.rows], dtype=np.float32)
    session = load_session(model_id)
    outputs = session.run(None, {session.get_inputs()[0].name: x})
    result = {"model_id": model_id, "predictions": outputs[0].ravel().tolist()}
    if len(outputs) > 1:
        result["probabilities"] = np.asarray(outputs[1]).tolist()
    return result
