"""Tests for doctor signup / login."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.records.auth import AuthRepository, hash_password, verify_password
from src.records.repository import RecordsRepository


def test_password_hash_roundtrip():
    stored = hash_password("secret12")
    assert verify_password("secret12", stored)
    assert not verify_password("wrong", stored)


def test_signup_and_login(tmp_path: Path):
    auth = AuthRepository(tmp_path / "auth.db")
    doc = auth.signup(full_name="Dr. Ada", email="ada@example.com", password="secret12")
    assert doc["doctor_id"].startswith("DOC-")
    assert doc["email"] == "ada@example.com"
    assert "_password_hash" in doc

    public = auth.login(email="ada@example.com", password="secret12")
    assert public["full_name"] == "Dr. Ada"
    assert "_password_hash" not in public

    with pytest.raises(ValueError, match="already exists"):
        auth.signup(full_name="Other", email="ada@example.com", password="secret12")

    with pytest.raises(ValueError, match="Invalid"):
        auth.login(email="ada@example.com", password="nope")


def test_visit_stores_doctor_id(tmp_path: Path):
    db = tmp_path / "both.db"
    auth = AuthRepository(db)
    repo = RecordsRepository(db)
    doctor = auth.signup(full_name="Dr. B", email="b@example.com", password="secret12")
    patient = repo.create_patient(
        name="Pat", phone="555", gender="Male", doctor_id=doctor["doctor_id"]
    )
    visit = repo.add_visit(
        patient["patient_id"],
        doctor_id=doctor["doctor_id"],
        ct_bytes=b"x",
        result={"label_key": "normal", "confidence": 0.6, "probs": {}, "banner": "x"},
    )
    assert visit["doctor_id"] == doctor["doctor_id"]
    assert patient["doctor_id"] == doctor["doctor_id"]


def test_migrate_pre_auth_visits_table(tmp_path: Path):
    """Existing clinic DBs created before auth lack visits.doctor_id."""
    import sqlite3

    from src.records.db import init_db

    db = tmp_path / "legacy.db"
    with sqlite3.connect(db) as conn:
        conn.executescript(
            """
            CREATE TABLE patients (
              patient_id TEXT PRIMARY KEY, name TEXT NOT NULL, age INTEGER, gender TEXT,
              created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE visits (
              visit_id TEXT PRIMARY KEY, patient_id TEXT NOT NULL, visit_at TEXT NOT NULL,
              clinical_json TEXT, ct_path TEXT, xray_path TEXT, label TEXT,
              confidence REAL, probs_json TEXT, banner TEXT, uncertain INTEGER DEFAULT 0,
              checkpoint TEXT, created_at TEXT NOT NULL
            );
            """
        )
    init_db(db)
    cols = {row[1] for row in sqlite3.connect(db).execute("PRAGMA table_info(visits)")}
    assert "doctor_id" in cols
    AuthRepository(db).signup(full_name="Dr. Mig", email="mig@example.com", password="secret12")
