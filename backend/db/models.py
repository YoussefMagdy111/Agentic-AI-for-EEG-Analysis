"""
backend/db/models.py — NeuroSim Lab Database Models
----------------------------------------------------
SQLite via SQLAlchemy. Tables:
  - users          : login credentials (hashed passwords)
  - patients       : patient registry
  - eeg_sessions   : each EDF upload + analysis result
  - compare_groups : groups of sessions for longitudinal comparison
"""

from __future__ import annotations
from datetime import datetime
from sqlalchemy import (
    create_engine, Column, Integer, String, Float,
    DateTime, Text, ForeignKey, Boolean, JSON,
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

Base = declarative_base()


# ── Users ─────────────────────────────────────────────────────────────────────
class User(Base):
    __tablename__ = "users"

    id            = Column(Integer, primary_key=True, index=True)
    username      = Column(String(50),  unique=True, nullable=False, index=True)
    email         = Column(String(120), unique=True, nullable=False)
    hashed_password = Column(String(200), nullable=False)
    full_name     = Column(String(100), nullable=True)
    role          = Column(String(20),  default="clinician")   # clinician | admin
    is_active     = Column(Boolean, default=True)
    created_at    = Column(DateTime, default=datetime.utcnow)

    patients      = relationship("Patient", back_populates="owner")


# ── Patients ──────────────────────────────────────────────────────────────────
class Patient(Base):
    __tablename__ = "patients"

    id             = Column(Integer, primary_key=True, index=True)
    owner_id       = Column(Integer, ForeignKey("users.id"), nullable=False)
    patient_code   = Column(String(50),  nullable=False)       # e.g. "PAT-0042"
    full_name      = Column(String(100), nullable=True)
    gender         = Column(String(10),  nullable=True)
    birthdate      = Column(String(20),  nullable=True)
    notes          = Column(Text, nullable=True)
    created_at     = Column(DateTime, default=datetime.utcnow)

    owner          = relationship("User", back_populates="patients")
    eeg_sessions   = relationship("EEGSession", back_populates="patient", cascade="all, delete-orphan")


# ── EEG Sessions ──────────────────────────────────────────────────────────────
class EEGSession(Base):
    __tablename__ = "eeg_sessions"

    id               = Column(Integer, primary_key=True, index=True)
    patient_id       = Column(Integer, ForeignKey("patients.id"), nullable=False)
    session_label    = Column(String(100), nullable=False)     # e.g. "Baseline Jan 2024"
    recorded_at      = Column(String(30),  nullable=True)      # from EDF header
    uploaded_at      = Column(DateTime, default=datetime.utcnow)

    # Signal summary (stored as JSON)
    eeg_summary      = Column(JSON, nullable=True)
    llm_report       = Column(Text, nullable=True)
    seizure_risk     = Column(String(20), nullable=True)       # low | moderate | high
    duration_sec     = Column(Float,  nullable=True)
    channels         = Column(Integer, nullable=True)
    sampling_rate    = Column(Float,  nullable=True)
    peaks_detected   = Column(Integer, nullable=True)
    n_events         = Column(Integer, default=0)

    # Metadata from EDF header
    patient_metadata = Column(JSON, nullable=True)

    patient          = relationship("Patient", back_populates="eeg_sessions")


# ── Compare Groups ────────────────────────────────────────────────────────────
class CompareGroup(Base):
    __tablename__ = "compare_groups"

    id             = Column(Integer, primary_key=True, index=True)
    patient_id     = Column(Integer, ForeignKey("patients.id"), nullable=False)
    label          = Column(String(100), nullable=False)
    session_ids    = Column(JSON, nullable=False)   # list of EEGSession IDs
    trend_report   = Column(Text, nullable=True)
    risk_trend     = Column(String(20), nullable=True)
    created_at     = Column(DateTime, default=datetime.utcnow)


# ══════════════════════════════════════════════════════════════════════════════
#  ENGINE + SESSION FACTORY
# ══════════════════════════════════════════════════════════════════════════════
def get_engine(db_url: str = "sqlite:///./neurosim.db"):
    return create_engine(db_url, connect_args={"check_same_thread": False})

def init_db(db_url: str = "sqlite:///./neurosim.db"):
    """Create all tables if they don't exist."""
    engine = get_engine(db_url)
    Base.metadata.create_all(bind=engine)
    return engine

def get_session_factory(engine):
    return sessionmaker(autocommit=False, autoflush=False, bind=engine)
