"""
backend/db/database.py — DB dependency + CRUD helpers
------------------------------------------------------
FastAPI dependency injection for SQLAlchemy sessions.
"""

from __future__ import annotations
from typing import Generator
from sqlalchemy.orm import Session
from .models import init_db, get_session_factory, EEGSession, Patient, User, CompareGroup
import os

_raw_url = os.getenv("DATABASE_URL", "sqlite:///./neurosim.db")
DB_URL = _raw_url if _raw_url.startswith("sqlite") else "sqlite:///./neurosim.db"
_engine  = init_db(DB_URL)
_factory = get_session_factory(_engine)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency — yields a DB session per request."""
    db = _factory()
    try:
        yield db
    finally:
        db.close()


# ── User CRUD ─────────────────────────────────────────────────────────────────
def get_user_by_username(db: Session, username: str) -> User | None:
    return db.query(User).filter(User.username == username).first()

def get_user_by_email(db: Session, email: str) -> User | None:
    return db.query(User).filter(User.email == email).first()

def create_user(db: Session, username: str, email: str,
                hashed_password: str, full_name: str = "", role: str = "clinician") -> User:
    user = User(username=username, email=email,
                hashed_password=hashed_password,
                full_name=full_name, role=role)
    db.add(user); db.commit(); db.refresh(user)
    return user


# ── Patient CRUD ──────────────────────────────────────────────────────────────
def get_patients(db: Session, owner_id: int) -> list[Patient]:
    return db.query(Patient).filter(Patient.owner_id == owner_id).all()

def get_patient(db: Session, patient_id: int, owner_id: int) -> Patient | None:
    return db.query(Patient).filter(
        Patient.id == patient_id, Patient.owner_id == owner_id
    ).first()

def create_patient(db: Session, owner_id: int, patient_code: str,
                   full_name: str = "", gender: str = "",
                   birthdate: str = "", notes: str = "") -> Patient:
    p = Patient(owner_id=owner_id, patient_code=patient_code,
                full_name=full_name, gender=gender,
                birthdate=birthdate, notes=notes)
    db.add(p); db.commit(); db.refresh(p)
    return p

def delete_patient(db: Session, patient_id: int, owner_id: int) -> bool:
    p = get_patient(db, patient_id, owner_id)
    if not p: return False
    db.delete(p); db.commit()
    return True


# ── EEG Session CRUD ──────────────────────────────────────────────────────────
def get_sessions_for_patient(db: Session, patient_id: int) -> list[EEGSession]:
    return (db.query(EEGSession)
              .filter(EEGSession.patient_id == patient_id)
              .order_by(EEGSession.uploaded_at.asc())
              .all())

def get_session(db: Session, session_id: int) -> EEGSession | None:
    return db.query(EEGSession).filter(EEGSession.id == session_id).first()

def create_eeg_session(db: Session, patient_id: int, session_label: str,
                       summary: dict, llm_report: str,
                       patient_metadata: dict | None = None) -> EEGSession:
    s = EEGSession(
        patient_id       = patient_id,
        session_label    = session_label,
        eeg_summary      = summary,
        llm_report       = llm_report,
        seizure_risk     = summary.get("seizure_risk"),
        duration_sec     = summary.get("duration_sec"),
        channels         = summary.get("channels"),
        sampling_rate    = summary.get("sampling_rate"),
        peaks_detected   = summary.get("peaks_detected"),
        n_events         = len(summary.get("epileptiform_events", [])),
        patient_metadata = patient_metadata,
        recorded_at      = (patient_metadata or {}).get("start_date", ""),
    )
    db.add(s); db.commit(); db.refresh(s)
    return s

def delete_eeg_session(db: Session, session_id: int) -> bool:
    s = get_session(db, session_id)
    if not s: return False
    db.delete(s); db.commit()
    return True


# ── Compare Group CRUD ────────────────────────────────────────────────────────
def create_compare_group(db: Session, patient_id: int, label: str,
                         session_ids: list[int], trend_report: str,
                         risk_trend: str) -> CompareGroup:
    cg = CompareGroup(patient_id=patient_id, label=label,
                      session_ids=session_ids, trend_report=trend_report,
                      risk_trend=risk_trend)
    db.add(cg); db.commit(); db.refresh(cg)
    return cg

def get_compare_groups(db: Session, patient_id: int) -> list[CompareGroup]:
    return (db.query(CompareGroup)
              .filter(CompareGroup.patient_id == patient_id)
              .order_by(CompareGroup.created_at.desc())
              .all())
