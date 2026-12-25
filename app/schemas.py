"""Contrats d'entrée et de sortie de l'API (validés par Pydantic)."""
from datetime import datetime
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, field_validator, model_validator


class Out(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    created_at: datetime


class DatabaseIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    kind: Literal["csv", "parquet", "postgresql", "sqlite", "bigquery", "sklearn", "autre"]
    uri: str = Field(max_length=500)
    n_rows: int | None = Field(None, ge=0)
    n_columns: int | None = Field(None, ge=0)
    target: str | None = Field(None, max_length=120)

    @field_validator("uri")
    @classmethod
    def no_secret(cls, value: str) -> str:
        if urlsplit(value).password:
            raise ValueError("L'URI ne doit pas contenir de mot de passe")
        return value


class DatabaseOut(DatabaseIn, Out):
    pass


class SimulationIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    database_id: int
    task: Literal["classification", "regression", "forecasting"]
    engine: str = Field("optuna", max_length=60)
    metric: str = Field(max_length=60)
    direction: Literal["maximize", "minimize"] = "maximize"


class SimulationOut(SimulationIn, Out):
    status: str
    finished_at: datetime | None


class SimulationStatus(BaseModel):
    status: Literal["running", "completed", "failed"]


class RunIn(BaseModel):
    algorithm: str = Field(min_length=1, max_length=80)
    status: Literal["completed", "failed"] = "completed"
    score: FiniteFloat | None = None
    params: dict = {}
    metrics: dict[str, FiniteFloat] = {}
    duration_s: FiniteFloat | None = Field(None, ge=0)

    @model_validator(mode="after")
    def score_required(self):
        if self.status == "completed" and self.score is None:
            raise ValueError("Un run terminé doit avoir un score")
        return self


class RunOut(RunIn, Out):
    simulation_id: int


class ModelOut(Out):
    run_id: int
    name: str
    stage: str
    features: list[str]
    size_bytes: int


class PredictIn(BaseModel):
    rows: list[dict[str, FiniteFloat]] = Field(min_length=1, max_length=1000)
