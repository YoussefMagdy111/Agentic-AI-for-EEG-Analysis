"""
backend/api/analysis_router.py — EEG Analysis Endpoints
---------------------------------------------------------
POST /api/analyze              — upload EDF, run full analysis, save to DB
POST /api/chat                 — chat about current session
POST /api/chat/reset           — clear chat history
POST /api/compare              — compare multiple saved sessions
POST /api/smart-suggestions    — generate contextual questions
GET  /api/report/pdf           — download PDF for current session
GET  /api/health               — health check
"""

from __future__ import annotations
import base64, os, tempfile
from typing import Optional

import mne
mne.set_log_level("WARNING")

from dotenv import load_dotenv
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.core.auth       import get_current_user
from backend.core.serializer import make_serializable
from backend.db.database     import get_db, create_eeg_session, get_session, get_patient
from backend.db.models       import User

load_dotenv()

router = APIRouter(prefix="/api", tags=["analysis"])

# ── In-memory active session (one per server process — dev mode) ──────────────
_active: dict = {
    "summary": None, "llm_report": None,
    "patient_metadata": None, "chat_agent": None,
}


# ── Lazy agent imports ────────────────────────────────────────────────────────
def _load_agents():
    from backend.agents.eeg_agent       import EEGAgent
    from backend.agents.explain_agent   import ExplainAgent
    from backend.agents.chat_agent      import ReportChatAgent
    from backend.agents.sleep_agent     import SleepAgent
    from backend.agents.comparator_agent import ComparatorAgent
    from backend.agents.pdf_report      import generate_pdf_report
    from backend.agents.PatientMetadataAgent import extract_edf_metadata
    return EEGAgent, ExplainAgent, ReportChatAgent, SleepAgent, ComparatorAgent, generate_pdf_report, extract_edf_metadata

try:
    from backend.agents.KnowledgeAgent import KnowledgeAgent
    _knowledge_ok = True
except Exception as e:
    print(f"⚠️  KnowledgeAgent unavailable: {e}")
    _knowledge_ok = False


# ── Schemas ───────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    message: str

class CompareSession(BaseModel):
    label:      str
    summary:    dict

class CompareRequest(BaseModel):
    sessions:   list[CompareSession]
    patient_id: Optional[int] = None
    group_label: Optional[str] = "Comparison"

class KnowledgeSearchRequest(BaseModel):
    query: str
    k: int = 3


# ── Health ────────────────────────────────────────────────────────────────────
@router.get("/health")
async def health():
    return {"status": "ok", "groq_key_set": bool(os.getenv("GROQ_API_KEY"))}


# ── Analyze ───────────────────────────────────────────────────────────────────
@router.post("/analyze")
async def analyze_eeg(
    file:           UploadFile = File(...),
    run_sleep:      bool = Form(False),
    run_knowledge:  bool = Form(False),
    patient_id:     int  = Form(...),
    session_label:  str  = Form("New Session"),
    current_user:   User = Depends(get_current_user),
    db:             Session = Depends(get_db),
):
    if not file.filename.endswith(".edf"):
        raise HTTPException(400, "Only .edf files are supported.")

    # Verify patient belongs to user
    patient = get_patient(db, patient_id, current_user.id)
    if not patient:
        raise HTTPException(404, "Patient not found.")

    EEGAgent, ExplainAgent, ReportChatAgent, SleepAgent, _, generate_pdf_report, extract_edf_metadata = _load_agents()

    contents = await file.read()
    with tempfile.NamedTemporaryFile(delete=False, suffix=".edf") as tmp:
        tmp.write(contents); tmp_path = tmp.name

    try:
        # Signal analysis
        summary = EEGAgent(tmp_path).analyze()
        _active["summary"] = summary

        # Patient metadata
        try:    patient_metadata = extract_edf_metadata(tmp_path)
        except: patient_metadata = None
        _active["patient_metadata"] = patient_metadata

        # Clinical report
        llm_report = ExplainAgent().generate_report(summary, patient_metadata)
        _active["llm_report"] = llm_report

        # Chat agent
        chat_agent = ReportChatAgent()
        chat_agent.load_context(summary, llm_report, patient_metadata=patient_metadata)
        _active["chat_agent"] = chat_agent

        # Sleep staging
        sleep_result = None
        if run_sleep:
            raw = mne.io.read_raw_edf(tmp_path, preload=True, verbose=False)
            raw.filter(0.5, min(100.0, raw.info["sfreq"]/2-1), verbose=False)
            sleep_result = SleepAgent().classify(raw, summary)
            if sleep_result.get("hypnogram_png"):
                sleep_result["hypnogram_png"] = base64.b64encode(
                    sleep_result["hypnogram_png"]).decode()

        # Knowledge RAG
        scientific_context = None
        if run_knowledge and _knowledge_ok:
            try:    scientific_context = KnowledgeAgent().enrich_analysis(summary)
            except Exception as e: scientific_context = f"RAG failed: {e}"

        # PSD image
        psd_b64 = None
        if summary.get("psd_png"):
            psd_b64 = base64.b64encode(summary["psd_png"]).decode()

        # Build clean summary for JSON + DB
        clean = {k: v for k, v in summary.items()
                 if k not in ("psd_png", "channel_names", "channel_info")}
        clean["bad_channels"]       = list(summary.get("bad_channels", []))
        clean["ica_excluded"]       = list(summary.get("ica_excluded", []))
        clean["epileptiform_events"]= [dict(e) for e in summary.get("epileptiform_events", [])]
        clean["epoch_band_power"]   = []

        # Save to DB
        db_session = create_eeg_session(
            db, patient_id, session_label,
            make_serializable(clean), llm_report, patient_metadata
        )

        return make_serializable({
            "success":            True,
            "session_id":         db_session.id,
            "summary":            clean,
            "patient_metadata":   patient_metadata,
            "llm_report":         llm_report,
            "psd_image_b64":      psd_b64,
            "sleep_result":       sleep_result,
            "scientific_context": scientific_context,
        })
    except Exception as e:
        raise HTTPException(500, f"Analysis failed: {e}")
    finally:
        try: os.unlink(tmp_path)
        except: pass


# ── Chat ──────────────────────────────────────────────────────────────────────
@router.post("/chat")
async def chat(
    req:          ChatRequest,
    current_user: User = Depends(get_current_user),
):
    agent = _active.get("chat_agent")
    if not agent:
        raise HTTPException(400, "No analysis loaded. Run analysis first.")
    try:
        return make_serializable(agent.chat(req.message))
    except Exception as e:
        raise HTTPException(500, f"Chat error: {e}")

@router.post("/chat/reset")
async def reset_chat(current_user: User = Depends(get_current_user)):
    if _active.get("chat_agent"):
        _active["chat_agent"].reset()
    return {"success": True}


# ── Smart Suggestions ─────────────────────────────────────────────────────────
@router.post("/smart-suggestions")
async def smart_suggestions(current_user: User = Depends(get_current_user)):
    if not _active.get("summary"):
        raise HTTPException(400, "No analysis loaded.")
    try:
        from langchain_groq import ChatGroq
        from langchain_core.messages import SystemMessage, HumanMessage
        summary = _active["summary"]
        rel     = summary.get("band_power_relative", {})
        risk    = summary.get("seizure_risk", "low")
        events  = summary.get("epileptiform_events", [])
        dominant = max(rel, key=rel.get) if rel else "Alpha"
        delta_pct = round(rel.get("Delta", 0) * 100, 1)
        alpha_pct = round(rel.get("Alpha", 0) * 100, 1)
        theta_pct = round(rel.get("Theta", 0) * 100, 1)
        event_types = list(set(e.get("type") for e in events))
        context = (f"Seizure risk: {risk.upper()}, Dominant: {dominant}, "
                   f"Delta: {delta_pct}%, Theta: {theta_pct}%, Alpha: {alpha_pct}%, "
                   f"Events: {len(events)} ({', '.join(event_types) or 'none'}), "
                   f"IAF: {summary.get('alpha_peak_freq') or 'not detected'} Hz")
        llm = ChatGroq(model="llama-3.3-70b-versatile",
                       groq_api_key=os.getenv("GROQ_API_KEY"), max_tokens=400)
        resp = llm.invoke([
            SystemMessage(content="Generate 6 specific clinical EEG follow-up questions. One per line, no numbering."),
            HumanMessage(content=f"EEG findings:\n{context}"),
        ])
        lines = [l.strip() for l in resp.content.strip().split("\n") if l.strip()]
        return {"suggestions": lines[:6]}
    except Exception as e:
        raise HTTPException(500, f"Suggestions failed: {e}")


# ── Compare ───────────────────────────────────────────────────────────────────
@router.post("/compare")
async def compare_sessions(
    req:          CompareRequest,
    current_user: User = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    if len(req.sessions) < 2:
        raise HTTPException(400, "At least 2 sessions required.")
    try:
        from backend.agents.comparator_agent import ComparatorAgent
        from backend.db.database import create_compare_group
        result = ComparatorAgent().compare(
            [{"label": s.label, "summary": s.summary} for s in req.sessions]
        )
        # Persist compare group if patient_id provided
        if req.patient_id:
            patient = get_patient(db, req.patient_id, current_user.id)
            if patient:
                create_compare_group(
                    db, req.patient_id, req.group_label,
                    [], result.get("trend_report",""), result.get("risk_trend","stable")
                )
        return make_serializable(result)
    except Exception as e:
        raise HTTPException(500, f"Comparison failed: {e}")


# ── Load saved session into active context ────────────────────────────────────
@router.post("/load-session/{session_id}")
async def load_saved_session(
    session_id:   int,
    current_user: User = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    """Load a previously saved EEG session back into the active chat context."""
    s = get_session(db, session_id)
    if not s:
        raise HTTPException(404, "Session not found.")
    p = get_patient(db, s.patient_id, current_user.id)
    if not p:
        raise HTTPException(403, "Access denied.")

    _, _, ReportChatAgent, _, _, _, _ = _load_agents()
    _active["summary"]          = s.eeg_summary
    _active["llm_report"]       = s.llm_report
    _active["patient_metadata"] = s.patient_metadata

    agent = ReportChatAgent()
    agent.load_context(s.eeg_summary, s.llm_report, patient_metadata=s.patient_metadata)
    _active["chat_agent"] = agent

    return {"success": True, "session_label": s.session_label}


# ── PDF Export ────────────────────────────────────────────────────────────────
@router.get("/report/pdf")
async def download_pdf(current_user: User = Depends(get_current_user)):
    if not _active.get("llm_report"):
        raise HTTPException(400, "No report loaded.")
    try:
        _, _, _, _, _, generate_pdf_report, _ = _load_agents()
        pdf_bytes = generate_pdf_report(
            _active["summary"], _active["llm_report"],
            _active["patient_metadata"], None,
        )
        pid = (_active.get("patient_metadata") or {}).get("patient_id", "")
        return Response(
            content=pdf_bytes, media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="neurosim_{pid}.pdf"'},
        )
    except Exception as e:
        raise HTTPException(500, f"PDF failed: {e}")


# ── Knowledge Base ────────────────────────────────────────────────────────────
@router.post("/knowledge/add")
async def add_to_knowledge(
    files:        list[UploadFile] = File(...),
    current_user: User = Depends(get_current_user),
):
    try:
        from langchain_community.vectorstores     import Chroma
        from langchain_community.embeddings       import HuggingFaceEmbeddings
        from langchain_community.document_loaders import PyPDFLoader, TextLoader
        from langchain_text_splitter              import RecursiveCharacterTextSplitter
        emb   = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        store = Chroma(persist_directory="eeg_knowledge_db", embedding_function=emb)
        spl   = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
        total = 0
        for uf in files:
            suf = ".pdf" if uf.filename.endswith(".pdf") else ".txt"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suf) as tmp:
                tmp.write(await uf.read()); tp = tmp.name
            loader = PyPDFLoader(tp) if suf == ".pdf" else TextLoader(tp)
            chunks = spl.split_documents(loader.load())
            for c in chunks: c.metadata["source_filename"] = uf.filename
            store.add_documents(chunks); total += len(chunks)
            os.unlink(tp)
        try: store.persist()
        except: pass
        return {"success": True, "chunks_added": total}
    except Exception as e:
        raise HTTPException(500, f"Knowledge add failed: {e}")

@router.post("/knowledge/search")
async def search_knowledge(
    req:          KnowledgeSearchRequest,
    current_user: User = Depends(get_current_user),
):
    try:
        from langchain_community.vectorstores import Chroma
        from langchain_community.embeddings  import HuggingFaceEmbeddings
        emb   = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        store = Chroma(persist_directory="eeg_knowledge_db", embedding_function=emb)
        results = store.similarity_search(req.query, k=req.k)
        return make_serializable({
            "results": [{"content": r.page_content[:600], "metadata": r.metadata} for r in results]
        })
    except Exception as e:
        raise HTTPException(500, f"Search failed: {e}")
