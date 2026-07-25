"""
backend/api/auth_router.py — Authentication Endpoints
------------------------------------------------------
POST /api/auth/register   — create new clinician account
POST /api/auth/login      — returns JWT access token
GET  /api/auth/me         — returns current user info
"""

from __future__ import annotations
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session
from pydantic import BaseModel, EmailStr

from backend.db.database import get_db, get_user_by_username, get_user_by_email, create_user
from backend.core.auth   import hash_password, verify_password, create_access_token, get_current_user
from backend.db.models   import User

router = APIRouter(prefix="/api/auth", tags=["auth"])


# ── Schemas ───────────────────────────────────────────────────────────────────
class RegisterRequest(BaseModel):
    username:   str
    email:      str
    password:   str
    full_name:  str = ""
    role:       str = "clinician"

class TokenResponse(BaseModel):
    access_token: str
    token_type:   str = "bearer"
    username:     str
    full_name:    str
    role:         str

class UserOut(BaseModel):
    id:        int
    username:  str
    email:     str
    full_name: str
    role:      str
    is_active: bool

    class Config:
        from_attributes = True


# ── Register ──────────────────────────────────────────────────────────────────
@router.post("/register", response_model=UserOut, status_code=201)
def register(req: RegisterRequest, db: Session = Depends(get_db)):
    if get_user_by_username(db, req.username):
        raise HTTPException(400, "Username already taken.")
    if get_user_by_email(db, req.email):
        raise HTTPException(400, "Email already registered.")
    if len(req.password) < 6:
        raise HTTPException(400, "Password must be at least 6 characters.")
    user = create_user(
        db, req.username, req.email,
        hash_password(req.password), req.full_name, req.role
    )
    return user


# ── Login ─────────────────────────────────────────────────────────────────────
@router.post("/login", response_model=TokenResponse)
def login(form: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    user = get_user_by_username(db, form.username)
    if not user or not verify_password(form.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if not user.is_active:
        raise HTTPException(400, "Account is disabled.")
    token = create_access_token({"sub": user.username})
    return TokenResponse(
        access_token=token,
        username=user.username,
        full_name=user.full_name or user.username,
        role=user.role,
    )


# ── Me ────────────────────────────────────────────────────────────────────────
@router.get("/me", response_model=UserOut)
def get_me(current_user: User = Depends(get_current_user)):
    return current_user
