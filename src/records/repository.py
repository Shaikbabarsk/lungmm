"""Patient + visit repository (one patient, many visits)."""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from src.records.db import connect, files_dir_for, init_db


def _now() -> str:
    return datetime.now().replace(microsecond=0).isoformat(sep=" ")


def generate_patient_id() -> str:
    stamp = datetime.now().strftime("%Y%m%d")
    suffix = uuid.uuid4().hex[:4].upper()
    return f"LMM-{stamp}-{suffix}"


def generate_visit_id() -> str:
    stamp = datetime.now().strftime("%Y%m%d%H%M%S")
    suffix = uuid.uuid4().hex[:4].upper()
    return f"VIS-{stamp}-{suffix}"


class RecordsRepository:
    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = init_db(db_path)

    def create_patient(self, *, name: str, age: int, gender: str) -> dict[str, Any]:
        name = name.strip()
        if not name:
            raise ValueError("Patient name is required")
        patient_id = generate_patient_id()
        now = _now()
        with connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO patients (patient_id, name, age, gender, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (patient_id, name, int(age), gender, now, now),
            )
            conn.commit()
        return self.get_patient(patient_id)

    def update_patient(
        self,
        patient_id: str,
        *,
        name: str | None = None,
        age: int | None = None,
        gender: str | None = None,
    ) -> dict[str, Any]:
        patient = self.get_patient(patient_id)
        if patient is None:
            raise KeyError(f"Unknown patient_id: {patient_id}")
        new_name = name.strip() if name is not None else patient["name"]
        new_age = int(age) if age is not None else patient["age"]
        new_gender = gender if gender is not None else patient["gender"]
        now = _now()
        with connect(self.db_path) as conn:
            conn.execute(
                "UPDATE patients SET name=?, age=?, gender=?, updated_at=? WHERE patient_id=?",
                (new_name, new_age, new_gender, now, patient_id),
            )
            conn.commit()
        return self.get_patient(patient_id)

    def get_patient(self, patient_id: str) -> dict[str, Any] | None:
        with connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM patients WHERE patient_id = ?", (patient_id,)
            ).fetchone()
        return dict(row) if row else None

    def find_patients(self, query: str = "", *, limit: int = 50) -> list[dict[str, Any]]:
        q = (query or "").strip()
        with connect(self.db_path) as conn:
            if not q:
                rows = conn.execute(
                    "SELECT p.*, "
                    "(SELECT COUNT(*) FROM visits v WHERE v.patient_id = p.patient_id) AS visit_count, "
                    "(SELECT v2.visit_at FROM visits v2 WHERE v2.patient_id = p.patient_id "
                    " ORDER BY v2.visit_at DESC LIMIT 1) AS last_visit_at, "
                    "(SELECT v3.label FROM visits v3 WHERE v3.patient_id = p.patient_id "
                    " ORDER BY v3.visit_at DESC LIMIT 1) AS last_label, "
                    "(SELECT v4.confidence FROM visits v4 WHERE v4.patient_id = p.patient_id "
                    " ORDER BY v4.visit_at DESC LIMIT 1) AS last_confidence "
                    "FROM patients p ORDER BY p.updated_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            else:
                like = f"%{q}%"
                rows = conn.execute(
                    "SELECT p.*, "
                    "(SELECT COUNT(*) FROM visits v WHERE v.patient_id = p.patient_id) AS visit_count, "
                    "(SELECT v2.visit_at FROM visits v2 WHERE v2.patient_id = p.patient_id "
                    " ORDER BY v2.visit_at DESC LIMIT 1) AS last_visit_at, "
                    "(SELECT v3.label FROM visits v3 WHERE v3.patient_id = p.patient_id "
                    " ORDER BY v3.visit_at DESC LIMIT 1) AS last_label, "
                    "(SELECT v4.confidence FROM visits v4 WHERE v4.patient_id = p.patient_id "
                    " ORDER BY v4.visit_at DESC LIMIT 1) AS last_confidence "
                    "FROM patients p "
                    "WHERE p.patient_id LIKE ? OR p.name LIKE ? "
                    "OR EXISTS (SELECT 1 FROM visits vx WHERE vx.patient_id = p.patient_id "
                    "           AND vx.visit_at LIKE ?) "
                    "ORDER BY p.updated_at DESC LIMIT ?",
                    (like, like, like, limit),
                ).fetchall()
        return [dict(r) for r in rows]

    def list_visits(self, patient_id: str) -> list[dict[str, Any]]:
        with connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM visits WHERE patient_id = ? ORDER BY visit_at DESC",
                (patient_id,),
            ).fetchall()
        return [self._visit_from_row(r) for r in rows]

    def get_visit(self, visit_id: str) -> dict[str, Any] | None:
        with connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM visits WHERE visit_id = ?", (visit_id,)
            ).fetchone()
        return self._visit_from_row(row) if row else None

    def add_visit(
        self,
        patient_id: str,
        *,
        visit_at: str | None = None,
        clinical: dict[str, Any] | None = None,
        ct_bytes: bytes | None = None,
        ct_name: str = "ct.png",
        xray_bytes: bytes | None = None,
        xray_name: str = "xray.png",
        result: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self.get_patient(patient_id) is None:
            raise KeyError(f"Unknown patient_id: {patient_id}")

        visit_id = generate_visit_id()
        visit_at = visit_at or _now()
        created_at = _now()
        result = result or {}

        folder = files_dir_for(patient_id, visit_id, self.db_path)
        ct_path = ""
        xray_path = ""
        from src.utils.paths import project_root

        root = project_root()

        def _rel(path: Path) -> str:
            try:
                return str(path.relative_to(root))
            except ValueError:
                return str(path)

        if ct_bytes:
            ct_file = folder / Path(ct_name).name
            ct_file.write_bytes(ct_bytes)
            ct_path = _rel(ct_file)
        if xray_bytes:
            xray_file = folder / Path(xray_name).name
            xray_file.write_bytes(xray_bytes)
            xray_path = _rel(xray_file)

        with connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO visits ("
                "visit_id, patient_id, visit_at, clinical_json, ct_path, xray_path, "
                "label, confidence, probs_json, banner, uncertain, checkpoint, created_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    visit_id,
                    patient_id,
                    visit_at,
                    json.dumps(clinical or {}),
                    ct_path,
                    xray_path,
                    result.get("label_key") or result.get("label"),
                    result.get("confidence"),
                    json.dumps(result.get("probs") or {}),
                    result.get("banner"),
                    1 if result.get("uncertain") else 0,
                    result.get("checkpoint"),
                    created_at,
                ),
            )
            conn.execute(
                "UPDATE patients SET updated_at=? WHERE patient_id=?",
                (created_at, patient_id),
            )
            conn.commit()
        return self.get_visit(visit_id)

    def stats(self) -> dict[str, Any]:
        with connect(self.db_path) as conn:
            n_patients = conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0]
            n_visits = conn.execute("SELECT COUNT(*) FROM visits").fetchone()[0]
            today = datetime.now().strftime("%Y-%m-%d")
            n_today = conn.execute(
                "SELECT COUNT(*) FROM visits WHERE visit_at LIKE ?", (f"{today}%",)
            ).fetchone()[0]
            n_mal = conn.execute(
                "SELECT COUNT(*) FROM visits WHERE lower(label) = 'malignant'"
            ).fetchone()[0]
        return {
            "patients": int(n_patients),
            "visits": int(n_visits),
            "visits_today": int(n_today),
            "malignant_flags": int(n_mal),
        }

    @staticmethod
    def _visit_from_row(row) -> dict[str, Any]:
        d = dict(row)
        try:
            d["clinical"] = json.loads(d.get("clinical_json") or "{}")
        except json.JSONDecodeError:
            d["clinical"] = {}
        try:
            d["probs"] = json.loads(d.get("probs_json") or "{}")
        except json.JSONDecodeError:
            d["probs"] = {}
        d["uncertain"] = bool(d.get("uncertain"))
        return d
