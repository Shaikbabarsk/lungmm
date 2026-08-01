"""Local patient/visit records for the clinic UI."""

from src.records.db import default_db_path, init_db
from src.records.repository import RecordsRepository, generate_patient_id, generate_visit_id

__all__ = [
    "RecordsRepository",
    "default_db_path",
    "generate_patient_id",
    "generate_visit_id",
    "init_db",
]
