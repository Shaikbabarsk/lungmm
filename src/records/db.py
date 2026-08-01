"""SQLite schema and connection helpers for patient records."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from src.utils.paths import ensure_dir, project_root, resolve_path

SCHEMA = """
CREATE TABLE IF NOT EXISTS patients (
  patient_id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  age INTEGER,
  gender TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS visits (
  visit_id TEXT PRIMARY KEY,
  patient_id TEXT NOT NULL,
  visit_at TEXT NOT NULL,
  clinical_json TEXT,
  ct_path TEXT,
  xray_path TEXT,
  label TEXT,
  confidence REAL,
  probs_json TEXT,
  banner TEXT,
  uncertain INTEGER DEFAULT 0,
  checkpoint TEXT,
  created_at TEXT NOT NULL,
  FOREIGN KEY (patient_id) REFERENCES patients(patient_id)
);

CREATE INDEX IF NOT EXISTS idx_patients_name ON patients(name);
CREATE INDEX IF NOT EXISTS idx_visits_patient ON visits(patient_id);
CREATE INDEX IF NOT EXISTS idx_visits_at ON visits(visit_at);
"""


def default_db_path() -> Path:
    return resolve_path("data/records/lungmm.db")


def connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path else default_db_path()
    ensure_dir(path.parent)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path: str | Path | None = None) -> Path:
    path = Path(db_path) if db_path else default_db_path()
    ensure_dir(path.parent)
    ensure_dir(path.parent / "files")
    with connect(path) as conn:
        conn.executescript(SCHEMA)
        conn.commit()
    gitkeep = path.parent / ".gitkeep"
    if not gitkeep.exists():
        gitkeep.write_text("", encoding="utf-8")
    return path


def files_dir_for(patient_id: str, visit_id: str, db_path: str | Path | None = None) -> Path:
    root = (Path(db_path) if db_path else default_db_path()).parent / "files"
    out = root / patient_id / visit_id
    ensure_dir(out)
    return out
