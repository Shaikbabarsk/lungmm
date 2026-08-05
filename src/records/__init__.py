"""Local patient/visit/doctor records for the clinic UI."""

from src.records.auth import AuthRepository, hash_password, verify_password
from src.records.db import default_db_path, init_db
from src.records.repository import RecordsRepository, generate_patient_id, generate_visit_id

__all__ = [
    "AuthRepository",
    "RecordsRepository",
    "default_db_path",
    "generate_patient_id",
    "generate_visit_id",
    "hash_password",
    "init_db",
    "verify_password",
]
