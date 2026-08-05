"""Doctor signup / login with salted password hashes (stdlib only)."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from src.records.db import connect, init_db

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _now() -> str:
    return datetime.now().replace(microsecond=0).isoformat(sep=" ")


def generate_doctor_id() -> str:
    stamp = datetime.now().strftime("%Y%m%d")
    suffix = uuid.uuid4().hex[:4].upper()
    return f"DOC-{stamp}-{suffix}"


def hash_password(password: str, *, salt: str | None = None) -> str:
    """Return ``salt$hexdigest`` using PBKDF2-HMAC-SHA256."""
    if salt is None:
        salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        120_000,
    ).hex()
    return f"{salt}${digest}"


def verify_password(password: str, stored: str) -> bool:
    try:
        salt, _digest = stored.split("$", 1)
    except ValueError:
        return False
    return hmac.compare_digest(hash_password(password, salt=salt), stored)


class AuthRepository:
    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = init_db(db_path)

    def signup(self, *, full_name: str, email: str, password: str) -> dict[str, Any]:
        full_name = full_name.strip()
        email = email.strip().lower()
        if not full_name:
            raise ValueError("Full name is required")
        if not _EMAIL_RE.match(email):
            raise ValueError("Enter a valid email address")
        if len(password) < 6:
            raise ValueError("Password must be at least 6 characters")
        if self.get_by_email(email) is not None:
            raise ValueError("An account with this email already exists")

        doctor_id = generate_doctor_id()
        now = _now()
        with connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO doctors (doctor_id, full_name, email, password_hash, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (doctor_id, full_name, email, hash_password(password), now),
            )
            conn.commit()
        doctor = self.get_by_id(doctor_id)
        assert doctor is not None
        return doctor

    def login(self, *, email: str, password: str) -> dict[str, Any]:
        email = email.strip().lower()
        doctor = self.get_by_email(email)
        if doctor is None or not verify_password(password, doctor["_password_hash"]):
            raise ValueError("Invalid email or password")
        return {k: v for k, v in doctor.items() if k != "_password_hash"}

    def get_by_email(self, email: str) -> dict[str, Any] | None:
        with connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM doctors WHERE email = ?", (email.strip().lower(),)
            ).fetchone()
        return self._row(row)

    def get_by_id(self, doctor_id: str) -> dict[str, Any] | None:
        with connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM doctors WHERE doctor_id = ?", (doctor_id,)
            ).fetchone()
        return self._row(row)

    def public_doctor(self, doctor_id: str | None) -> dict[str, Any] | None:
        if not doctor_id:
            return None
        d = self.get_by_id(doctor_id)
        if d is None:
            return None
        return {k: v for k, v in d.items() if k != "_password_hash"}

    @staticmethod
    def _row(row) -> dict[str, Any] | None:
        if row is None:
            return None
        d = dict(row)
        d["_password_hash"] = d.pop("password_hash")
        return d
