"""Étape 1 : les quatre tables et leurs liens."""
import pytest

from app.database import Base

COLUMNS = {
    "simulations": {"id", "name", "task", "engine", "metric", "direction", "status",
                    "database_id", "created_at", "finished_at"},
    "runs": {"id", "simulation_id", "algorithm", "status", "score", "params", "metrics",
             "duration_s", "created_at"},
    "models": {"id", "run_id", "name", "stage", "features", "size_bytes", "artifact", "created_at"},
}


@pytest.mark.parametrize("table", COLUMNS)
def test_colonnes(table):
    missing = COLUMNS[table] - set(Base.metadata.tables[table].columns.keys())
    assert not missing, f"Colonnes manquantes dans {table} : {sorted(missing)}"


@pytest.mark.parametrize("table,column,target", [
    ("simulations", "database_id", "databases.id"),
    ("runs", "simulation_id", "simulations.id"),
    ("models", "run_id", "runs.id"),
])
def test_cles_etrangeres(table, column, target):
    columns = Base.metadata.tables[table].columns
    assert column in columns, f"Colonne {column} manquante dans {table}"
    assert {fk.target_fullname for fk in columns[column].foreign_keys} == {target}


@pytest.mark.parametrize("table,column", [
    ("simulations", "finished_at"), ("runs", "score"), ("runs", "duration_s")])
def test_colonnes_facultatives(table, column):
    columns = Base.metadata.tables[table].columns
    assert column in columns, f"Colonne {column} manquante dans {table}"
    assert columns[column].nullable
