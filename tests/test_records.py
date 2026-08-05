"""Tests for patient/visit records repository."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.records.auth import AuthRepository
from src.records.repository import RecordsRepository


def _doctor(tmp_path: Path, email: str = "doc@example.com"):
    auth = AuthRepository(tmp_path / "clinic.db")
    return auth.signup(full_name="Dr. Test", email=email, password="secret12")


def test_create_patient_and_two_visits_same_id(tmp_path: Path):
    db = tmp_path / "clinic.db"
    doctor = AuthRepository(db).signup(
        full_name="Dr. Test", email="a@example.com", password="secret12"
    )
    repo = RecordsRepository(db)
    doc_id = doctor["doctor_id"]

    p = repo.create_patient(
        name="Test Patient", phone="9998887777", gender="Female", doctor_id=doc_id
    )
    pid = p["patient_id"]
    assert pid.startswith("LMM-")
    assert p.get("phone") == "9998887777"
    assert p.get("doctor_id") == doc_id

    v1 = repo.add_visit(
        pid,
        doctor_id=doc_id,
        visit_at="2026-08-01 10:00:00",
        clinical={"age": 50.0},
        ct_bytes=b"fake-ct-1",
        ct_name="ct1.png",
        result={
            "label_key": "normal",
            "label": "Normal",
            "confidence": 0.7,
            "probs": {"benign": 0.1, "malignant": 0.2, "normal": 0.7},
            "banner": "No Cancer Detected",
            "uncertain": False,
            "checkpoint": "best.pt",
        },
    )
    v2 = repo.add_visit(
        pid,
        doctor_id=doc_id,
        visit_at="2026-08-02 11:00:00",
        clinical={"age": 51.0, "smoking": 0.4},
        ct_bytes=b"fake-ct-2",
        ct_name="ct2.png",
        result={
            "label_key": "malignant",
            "label": "Malignant",
            "confidence": 0.8,
            "probs": {"benign": 0.05, "malignant": 0.8, "normal": 0.15},
            "banner": "Cancer Detected",
            "uncertain": False,
        },
    )

    patients = repo.find_patients("Test", doctor_id=doc_id)
    assert len(patients) == 1
    assert patients[0]["patient_id"] == pid
    assert patients[0]["visit_count"] == 2
    # Age column comes from latest visit clinical (v2 → 51)
    assert patients[0]["age"] == 51

    by_id = repo.find_patients(pid, doctor_id=doc_id)
    assert len(by_id) == 1

    by_date = repo.find_patients("2026-08-02", doctor_id=doc_id)
    assert any(x["patient_id"] == pid for x in by_date)

    by_phone = repo.find_patients("999888", doctor_id=doc_id)
    assert len(by_phone) == 1

    visits = repo.list_visits(pid, doctor_id=doc_id)
    assert len(visits) == 2
    assert {v1["visit_id"], v2["visit_id"]} == {visits[0]["visit_id"], visits[1]["visit_id"]}

    # Still only one patient row for this doctor
    assert len(repo.find_patients(doctor_id=doc_id, limit=100)) == 1


def test_stats(tmp_path: Path):
    db = tmp_path / "s.db"
    doctor = AuthRepository(db).signup(
        full_name="Dr. S", email="s@example.com", password="secret12"
    )
    repo = RecordsRepository(db)
    doc_id = doctor["doctor_id"]
    assert repo.stats(doctor_id=doc_id)["patients"] == 0
    repo.create_patient(name="A", phone="", gender="Male", doctor_id=doc_id)
    assert repo.stats(doctor_id=doc_id)["patients"] == 1


def test_update_and_delete_patient(tmp_path: Path):
    db = tmp_path / "ud.db"
    doctor = AuthRepository(db).signup(
        full_name="Dr. U", email="u@example.com", password="secret12"
    )
    repo = RecordsRepository(db)
    doc_id = doctor["doctor_id"]
    p = repo.create_patient(name="Old", phone="111", gender="Male", doctor_id=doc_id)
    pid = p["patient_id"]
    repo.add_visit(
        pid, doctor_id=doc_id, ct_bytes=b"x", result={"label_key": "normal", "confidence": 0.5}
    )
    updated = repo.update_patient(pid, doctor_id=doc_id, name="New", phone="222", gender="Female")
    assert updated["name"] == "New"
    assert updated["phone"] == "222"
    assert updated["gender"] == "Female"
    repo.delete_patient(pid, doctor_id=doc_id)
    assert repo.get_patient(pid, doctor_id=doc_id) is None
    assert repo.list_visits(pid, doctor_id=doc_id) == []
    assert repo.stats(doctor_id=doc_id)["patients"] == 0


def test_patients_are_private_per_doctor(tmp_path: Path):
    db = tmp_path / "iso.db"
    auth = AuthRepository(db)
    repo = RecordsRepository(db)
    a = auth.signup(full_name="Dr. A", email="a@ex.com", password="secret12")
    b = auth.signup(full_name="Dr. B", email="b@ex.com", password="secret12")

    pa = repo.create_patient(name="Alice", phone="1", gender="Female", doctor_id=a["doctor_id"])
    pb = repo.create_patient(name="Bob", phone="2", gender="Male", doctor_id=b["doctor_id"])

    assert len(repo.find_patients(doctor_id=a["doctor_id"])) == 1
    assert repo.find_patients(doctor_id=a["doctor_id"])[0]["patient_id"] == pa["patient_id"]
    assert len(repo.find_patients(doctor_id=b["doctor_id"])) == 1
    assert repo.find_patients(doctor_id=b["doctor_id"])[0]["patient_id"] == pb["patient_id"]

    assert repo.get_patient(pa["patient_id"], doctor_id=b["doctor_id"]) is None
    assert repo.get_patient(pb["patient_id"], doctor_id=a["doctor_id"]) is None
    assert repo.list_visits(pa["patient_id"], doctor_id=b["doctor_id"]) == []

    with pytest.raises(KeyError):
        repo.add_visit(
            pa["patient_id"],
            doctor_id=b["doctor_id"],
            ct_bytes=b"x",
            result={"label_key": "normal", "confidence": 0.5},
        )

    assert repo.stats(doctor_id=a["doctor_id"])["patients"] == 1
    assert repo.stats(doctor_id=b["doctor_id"])["patients"] == 1
