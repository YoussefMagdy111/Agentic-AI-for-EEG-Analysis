"""
backend/api/patients_router.py — Patient Management Endpoints
--------------------------------------------------------------
GET    /api/patients              — list all patients for current user
POST   /api/patients              — create a new patient record
GET    /api/patients/{id}         — get patient details + session history
DELETE /api/patients/{id}         — delete patient + all sessions
GET    /api/patients/{id}/sessions — list EEG sessions for patient
DELETE /api/sessions/{id}         — delete a single EEG session
"""

from __future__ import annotations
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from pydantic import BaseModel
from typing import Optional

from backend.db.database import (
    get_db, get_patients, get_patient, create_patient,
    delete_patient, get_sessions_for_patient, get_session,
    delete_eeg_session, get_compare_groups,
)
from backend.core.auth import get_current_user
from backend.db.models import User

router = APIRouter(prefix="/api/patients", tags=["patients"])


# ── Schemas ───────────────────────────────────────────────────────────────────
class PatientCreate(BaseModel):
    patient_code: str
    full_name:    str = ""
    gender:       str = ""
    birthdate:    str = ""
    notes:        str = ""

class PatientOut(BaseModel):
    id:           int
    patient_code: str
    full_name:    str | None
    gender:       str | None
    birthdate:    str | None
    notes:        str | None
    session_count: int = 0

class SessionOut(BaseModel):
    id:            int
    session_label: str
    seizure_risk:  str | None
    duration_sec:  float | None
    channels:      int | None
    n_events:      int | None
    recorded_at:   str | None
    uploaded_at:   str


# ── List patients ─────────────────────────────────────────────────────────────
@router.get("/", response_model=list[PatientOut])
def list_patients(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    patients = get_patients(db, current_user.id)
    result   = []
    for p in patients:
        sessions = get_sessions_for_patient(db, p.id)
        result.append(PatientOut(
            id=p.id, patient_code=p.patient_code,
            full_name=p.full_name, gender=p.gender,
            birthdate=p.birthdate, notes=p.notes,
            session_count=len(sessions),
        ))
    return result


# ── Create patient ────────────────────────────────────────────────────────────
@router.post("/", response_model=PatientOut, status_code=201)
def create_patient_endpoint(
    req: PatientCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    p = create_patient(
        db, current_user.id, req.patient_code,
        req.full_name, req.gender, req.birthdate, req.notes,
    )
    return PatientOut(
        id=p.id, patient_code=p.patient_code,
        full_name=p.full_name, gender=p.gender,
        birthdate=p.birthdate, notes=p.notes,
        session_count=0,
    )


# ── Get patient + sessions ────────────────────────────────────────────────────
@router.get("/{patient_id}")
def get_patient_detail(
    patient_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    p = get_patient(db, patient_id, current_user.id)
    if not p:
        raise HTTPException(404, "Patient not found.")
    sessions = get_sessions_for_patient(db, p.id)
    groups   = get_compare_groups(db, p.id)
    return {
        "id":           p.id,
        "patient_code": p.patient_code,
        "full_name":    p.full_name,
        "gender":       p.gender,
        "birthdate":    p.birthdate,
        "notes":        p.notes,
        "sessions": [
            {
                "id":            s.id,
                "session_label": s.session_label,
                "seizure_risk":  s.seizure_risk,
                "duration_sec":  s.duration_sec,
                "channels":      s.channels,
                "n_events":      s.n_events,
                "recorded_at":   s.recorded_at,
                "uploaded_at":   s.uploaded_at.isoformat() if s.uploaded_at else "",
            }
            for s in sessions
        ],
        "compare_groups": [
            {
                "id":          cg.id,
                "label":       cg.label,
                "risk_trend":  cg.risk_trend,
                "session_ids": cg.session_ids,
                "created_at":  cg.created_at.isoformat() if cg.created_at else "",
            }
            for cg in groups
        ],
    }


# ── Delete patient ────────────────────────────────────────────────────────────
@router.delete("/{patient_id}")
def delete_patient_endpoint(
    patient_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    ok = delete_patient(db, patient_id, current_user.id)
    if not ok:
        raise HTTPException(404, "Patient not found.")
    return {"success": True}


# ── Delete session ────────────────────────────────────────────────────────────
@router.delete("/sessions/{session_id}")
def delete_session_endpoint(
    session_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    s = get_session(db, session_id)
    if not s:
        raise HTTPException(404, "Session not found.")
    # Verify ownership via patient
    p = get_patient(db, s.patient_id, current_user.id)
    if not p:
        raise HTTPException(403, "Access denied.")
    delete_eeg_session(db, session_id)
    return {"success": True}


# ── Get full session detail (summary + report) ────────────────────────────────
@router.get("/sessions/{session_id}")
def get_session_detail(
    session_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    s = get_session(db, session_id)
    if not s:
        raise HTTPException(404, "Session not found.")
    p = get_patient(db, s.patient_id, current_user.id)
    if not p:
        raise HTTPException(403, "Access denied.")
    return {
        "id":               s.id,
        "session_label":    s.session_label,
        "seizure_risk":     s.seizure_risk,
        "duration_sec":     s.duration_sec,
        "channels":         s.channels,
        "n_events":         s.n_events,
        "recorded_at":      s.recorded_at,
        "uploaded_at":      s.uploaded_at.isoformat() if s.uploaded_at else "",
        "eeg_summary":      s.eeg_summary,
        "llm_report":       s.llm_report,
        "patient_metadata": s.patient_metadata,
    }
