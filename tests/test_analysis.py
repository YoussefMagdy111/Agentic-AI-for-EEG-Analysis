

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from backend.core.auth       import hash_password, verify_password, create_access_token, decode_token
from backend.core.serializer import make_serializable
import numpy as np


# ── Auth tests ────────────────────────────────────────────────────
def test_password_hash_and_verify():
    hashed = hash_password("testpassword123")
    assert verify_password("testpassword123", hashed)
    assert not verify_password("wrongpassword", hashed)

def test_jwt_token_roundtrip():
    token   = create_access_token({"sub": "testuser"})
    payload = decode_token(token)
    assert payload["sub"] == "testuser"

def test_invalid_token_raises():
    with pytest.raises(Exception):
        decode_token("not.a.valid.token")


# ── Serializer tests ──────────────────────────────────────────────
def test_make_serializable_numpy_int():
    result = make_serializable({"value": np.int64(42)})
    assert result == {"value": 42}
    assert type(result["value"]) is int

def test_make_serializable_numpy_float():
    result = make_serializable({"value": np.float64(3.14)})
    assert abs(result["value"] - 3.14) < 0.001
    assert type(result["value"]) is float

def test_make_serializable_ndarray():
    result = make_serializable({"arr": np.array([1, 2, 3])})
    assert result == {"arr": [1, 2, 3]}

def test_make_serializable_nested():
    data = {"a": np.int64(1), "b": {"c": np.float64(2.5), "d": [np.int64(3)]}}
    result = make_serializable(data)
    assert result == {"a": 1, "b": {"c": 2.5, "d": [3]}}

def test_make_serializable_bytes_stripped():
    result = make_serializable({"img": b"rawbytes"})
    assert result == {"img": None}


# ── Comparator tests ──────────────────────────────────────────────
def test_comparator_needs_two_sessions():
    from backend.agents.comparator_agent import ComparatorAgent
    # Should return error dict without calling LLM
    agent = ComparatorAgent.__new__(ComparatorAgent)
    result = agent.compare([{"label": "only one", "summary": {}}])
    assert "error" in result
