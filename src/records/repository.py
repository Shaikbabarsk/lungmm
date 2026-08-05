"""Patient + visit repository (one patient, many visits; private per doctor)."""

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

    def create_patient(
        self,
        *,
        name: str,
        gender: str,
        phone: str = "",
        doctor_id: str,
    ) -> dict[str, Any]:
        name = name.strip()
        if not name:
            raise ValueError("Patient name is required")
        doctor_id = (doctor_id or "").strip()
        if not doctor_id:
            raise ValueError("doctor_id is required")
        phone = (phone or "").strip()
        patient_id = generate_patient_id()
        now = _now()
        with connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO patients "
                "(patient_id, doctor_id, name, age, phone, gender, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (patient_id, doctor_id, name, None, phone, gender, now, now),
            )
            conn.commit()
        return self.get_patient(patient_id, doctor_id=doctor_id)

    def update_patient(
        self,
        patient_id: str,
        *,
        doctor_id: str,
        name: str | None = None,
        phone: str | None = None,
        gender: str | None = None,
    ) -> dict[str, Any]:
        patient = self.get_patient(patient_id, doctor_id=doctor_id)
        if patient is None:
            raise KeyError(f"Unknown patient_id: {patient_id}")
        new_name = name.strip() if name is not None else patient["name"]
        new_phone = phone.strip() if phone is not None else (patient.get("phone") or "")
        new_gender = gender if gender is not None else patient["gender"]
        now = _now()
        with connect(self.db_path) as conn:
            conn.execute(
                "UPDATE patients SET name=?, phone=?, gender=?, updated_at=? "
                "WHERE patient_id=? AND doctor_id=?",
                (new_name, new_phone, new_gender, now, patient_id, doctor_id),
            )
            conn.commit()
        return self.get_patient(patient_id, doctor_id=doctor_id)

    def delete_patient(self, patient_id: str, *, doctor_id: str) -> None:
        """Remove patient and all visits (academic demo; files on disk are left as-is)."""
        if self.get_patient(patient_id, doctor_id=doctor_id) is None:
            raise KeyError(f"Unknown patient_id: {patient_id}")
        with connect(self.db_path) as conn:
            conn.execute("DELETE FROM visits WHERE patient_id = ?", (patient_id,))
            conn.execute(
                "DELETE FROM patients WHERE patient_id = ? AND doctor_id = ?",
                (patient_id, doctor_id),
            )
            conn.commit()

    def get_patient(self, patient_id: str, *, doctor_id: str) -> dict[str, Any] | None:
        doctor_id = (doctor_id or "").strip()
        if not doctor_id:
            return None
        with connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM patients WHERE patient_id = ? AND doctor_id = ?",
                (patient_id, doctor_id),
            ).fetchone()
        return dict(row) if row else None

    def find_patients(
        self,
        query: str = "",
        *,
        doctor_id: str,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        doctor_id = (doctor_id or "").strip()
        if not doctor_id:
            return []
        q = (query or "").strip()
        # Age for the table comes from the latest visit clinical JSON (not patients.age).
        select_sql = (
            "SELECT p.*, "
            "(SELECT COUNT(*) FROM visits v WHERE v.patient_id = p.patient_id) AS visit_count, "
            "(SELECT v2.visit_at FROM visits v2 WHERE v2.patient_id = p.patient_id "
            " ORDER BY v2.visit_at DESC LIMIT 1) AS last_visit_at, "
            "(SELECT v3.label FROM visits v3 WHERE v3.patient_id = p.patient_id "
            " ORDER BY v3.visit_at DESC LIMIT 1) AS last_label, "
            "(SELECT v4.confidence FROM visits v4 WHERE v4.patient_id = p.patient_id "
            " ORDER BY v4.visit_at DESC LIMIT 1) AS last_confidence, "
            "(SELECT v5.clinical_json FROM visits v5 WHERE v5.patient_id = p.patient_id "
            " ORDER BY v5.visit_at DESC LIMIT 1) AS last_clinical_json "
        )
        with connect(self.db_path) as conn:
            if not q:
                rows = conn.execute(
                    select_sql
                    + "FROM patients p WHERE p.doctor_id = ? "
                    "ORDER BY p.updated_at DESC LIMIT ?",
                    (doctor_id, limit),
                ).fetchall()
            else:
                like = f"%{q}%"
                rows = conn.execute(
                    select_sql
                    + "FROM patients p "
                    "WHERE p.doctor_id = ? AND ("
                    " p.patient_id LIKE ? OR p.name LIKE ? OR IFNULL(p.phone, '') LIKE ? "
                    " OR EXISTS (SELECT 1 FROM visits vx WHERE vx.patient_id = p.patient_id "
                    "            AND vx.visit_at LIKE ?)"
                    ") "
                    "ORDER BY p.updated_at DESC LIMIT ?",
                    (doctor_id, like, like, like, like, limit),
                ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["age"] = self._age_from_clinical_json(d.pop("last_clinical_json", None))
            out.append(d)
        return out

    @staticmethod
    def _age_from_clinical_json(raw: str | None) -> int | float | None:
        if not raw:
            return None
        try:
            clinical = json.loads(raw)
        except json.JSONDecodeError:
            return None
        if not isinstance(clinical, dict) or clinical.get("age") is None:
            return None
        try:
            age = float(clinical["age"])
        except (TypeError, ValueError):
            return None
        return int(age) if age.is_integer() else age

    def list_visits(self, patient_id: str, *, doctor_id: str) -> list[dict[str, Any]]:
        if self.get_patient(patient_id, doctor_id=doctor_id) is None:
            return []
        with connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM visits WHERE patient_id = ? ORDER BY visit_at DESC",
                (patient_id,),
            ).fetchall()
        return [self._visit_from_row(r) for r in rows]

    def get_visit(self, visit_id: str, *, doctor_id: str | None = None) -> dict[str, Any] | None:
        with connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM visits WHERE visit_id = ?", (visit_id,)
            ).fetchone()
        if row is None:
            return None
        visit = self._visit_from_row(row)
        if doctor_id:
            if self.get_patient(visit["patient_id"], doctor_id=doctor_id) is None:
                return None
        return visit

    def add_visit(
        self,
        patient_id: str,
        *,
        doctor_id: str | None = None,
        visit_at: str | None = None,
        clinical: dict[str, Any] | None = None,
        ct_bytes: bytes | None = None,
        ct_name: str = "ct.png",
        xray_bytes: bytes | None = None,
        xray_name: str = "xray.png",
        result: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        doctor_id = (doctor_id or "").strip() or None
        if not doctor_id or self.get_patient(patient_id, doctor_id=doctor_id) is None:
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
                "visit_id, patient_id, doctor_id, visit_at, clinical_json, ct_path, xray_path, "
                "label, confidence, probs_json, banner, uncertain, checkpoint, created_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    visit_id,
                    patient_id,
                    doctor_id,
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
                "UPDATE patients SET updated_at=? WHERE patient_id=? AND doctor_id=?",
                (created_at, patient_id, doctor_id),
            )
            conn.commit()
        return self.get_visit(visit_id, doctor_id=doctor_id)

    def stats(self, *, doctor_id: str) -> dict[str, Any]:
        doctor_id = (doctor_id or "").strip()
        if not doctor_id:
            return {
                "patients": 0,
                "visits": 0,
                "visits_today": 0,
                "malignant_flags": 0,
            }
        with connect(self.db_path) as conn:
            n_patients = conn.execute(
                "SELECT COUNT(*) FROM patients WHERE doctor_id = ?", (doctor_id,)
            ).fetchone()[0]
            n_visits = conn.execute(
                "SELECT COUNT(*) FROM visits v "
                "JOIN patients p ON p.patient_id = v.patient_id "
                "WHERE p.doctor_id = ?",
                (doctor_id,),
            ).fetchone()[0]
            today = datetime.now().strftime("%Y-%m-%d")
            n_today = conn.execute(
                "SELECT COUNT(*) FROM visits v "
                "JOIN patients p ON p.patient_id = v.patient_id "
                "WHERE p.doctor_id = ? AND v.visit_at LIKE ?",
                (doctor_id, f"{today}%"),
            ).fetchone()[0]
            n_mal = conn.execute(
                "SELECT COUNT(*) FROM visits v "
                "JOIN patients p ON p.patient_id = v.patient_id "
                "WHERE p.doctor_id = ? AND lower(v.label) = 'malignant'",
                (doctor_id,),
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
