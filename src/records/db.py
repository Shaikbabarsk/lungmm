"""SQLite schema and connection helpers for patient / doctor records."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from src.utils.paths import ensure_dir, resolve_path

SCHEMA = """
CREATE TABLE IF NOT EXISTS doctors (
  doctor_id TEXT PRIMARY KEY,
  full_name TEXT NOT NULL,
  email TEXT NOT NULL UNIQUE,
  password_hash TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS patients (
  patient_id TEXT PRIMARY KEY,
  doctor_id TEXT,
  name TEXT NOT NULL,
  age INTEGER,
  phone TEXT,
  gender TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  FOREIGN KEY (doctor_id) REFERENCES doctors(doctor_id)
);

CREATE TABLE IF NOT EXISTS visits (
  visit_id TEXT PRIMARY KEY,
  patient_id TEXT NOT NULL,
  doctor_id TEXT,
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
  FOREIGN KEY (patient_id) REFERENCES patients(patient_id),
  FOREIGN KEY (doctor_id) REFERENCES doctors(doctor_id)
);

CREATE INDEX IF NOT EXISTS idx_doctors_email ON doctors(email);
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


def _migrate(conn: sqlite3.Connection) -> None:
    """Add columns/tables/indexes for older local DBs created before auth.

    ``CREATE TABLE IF NOT EXISTS`` does not alter an existing ``visits`` table,
    so ``doctor_id`` must be added via ALTER before any index on that column.
    """
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS doctors (
          doctor_id TEXT PRIMARY KEY,
          full_name TEXT NOT NULL,
          email TEXT NOT NULL UNIQUE,
          password_hash TEXT NOT NULL,
          created_at TEXT NOT NULL
        );
        """
    )
    cols = {row[1] for row in conn.execute("PRAGMA table_info(visits)").fetchall()}
    if cols and "doctor_id" not in cols:
        conn.execute("ALTER TABLE visits ADD COLUMN doctor_id TEXT")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_visits_doctor ON visits(doctor_id)"
    )
    patient_cols = {
        row[1] for row in conn.execute("PRAGMA table_info(patients)").fetchall()
    }
    if patient_cols and "phone" not in patient_cols:
        conn.execute("ALTER TABLE patients ADD COLUMN phone TEXT")
    if patient_cols and "doctor_id" not in patient_cols:
        conn.execute("ALTER TABLE patients ADD COLUMN doctor_id TEXT")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_patients_doctor ON patients(doctor_id)"
    )
    # Backfill ownership from the most recent visit's doctor_id when possible
    conn.execute(
        """
        UPDATE patients
        SET doctor_id = (
          SELECT v.doctor_id FROM visits v
          WHERE v.patient_id = patients.patient_id
            AND v.doctor_id IS NOT NULL AND v.doctor_id != ''
          ORDER BY v.visit_at DESC LIMIT 1
        )
        WHERE doctor_id IS NULL OR doctor_id = ''
        """
    )


def init_db(db_path: str | Path | None = None) -> Path:
    path = Path(db_path) if db_path else default_db_path()
    ensure_dir(path.parent)
    ensure_dir(path.parent / "files")
    with connect(path) as conn:
        conn.executescript(SCHEMA)
        _migrate(conn)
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
