"""Tests for patient/visit records repository."""

from __future__ import annotations

from pathlib import Path

from src.records.repository import RecordsRepository


def test_create_patient_and_two_visits_same_id(tmp_path: Path):
    db = tmp_path / "test.db"
    repo = RecordsRepository(db)

    p = repo.create_patient(name="Test Patient", age=50, gender="Female")
    pid = p["patient_id"]
    assert pid.startswith("LMM-")

    v1 = repo.add_visit(
        pid,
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
        visit_at="2026-08-02 11:00:00",
        clinical={"age": 50.0, "smoking": 0.4},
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

    patients = repo.find_patients("Test")
    assert len(patients) == 1
    assert patients[0]["patient_id"] == pid
    assert patients[0]["visit_count"] == 2

    by_id = repo.find_patients(pid)
    assert len(by_id) == 1

    by_date = repo.find_patients("2026-08-02")
    assert any(x["patient_id"] == pid for x in by_date)

    visits = repo.list_visits(pid)
    assert len(visits) == 2
    assert {v1["visit_id"], v2["visit_id"]} == {visits[0]["visit_id"], visits[1]["visit_id"]}

    # Still only one patient row
    assert len(repo.find_patients(limit=100)) == 1


def test_stats(tmp_path: Path):
    repo = RecordsRepository(tmp_path / "s.db")
    assert repo.stats()["patients"] == 0
    repo.create_patient(name="A", age=40, gender="Male")
    assert repo.stats()["patients"] == 1
