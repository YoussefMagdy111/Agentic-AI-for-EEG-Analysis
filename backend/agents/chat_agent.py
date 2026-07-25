

from __future__ import annotations
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

load_dotenv()
MAX_HISTORY = 20


class ReportChatAgent:
    def __init__(self, model_name: str = "llama-3.3-70b-versatile"):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not found. Check your .env file.")
        self.llm = ChatGroq(model=model_name, groq_api_key=api_key, max_tokens=1000, temperature=0.4)
        self._system_prompt  = ""
        self._history: list  = []
        self._context_loaded = False

    def load_context(self, eeg_summary, first_report, second_opinion=None, patient_metadata=None):
        self._history        = []
        self._context_loaded = True
        self._system_prompt  = self._build_system_prompt(eeg_summary, first_report, second_opinion, patient_metadata)

    def chat(self, user_message: str) -> dict:
        if not self._context_loaded:
            return {"reply": "Please run an EEG analysis first.", "suggestions": []}
        self._history.append(HumanMessage(content=user_message))
        if len(self._history) > MAX_HISTORY:
            self._history = self._history[-MAX_HISTORY:]
        response = self.llm.invoke([SystemMessage(content=self._system_prompt), *self._history])
        reply = response.content
        self._history.append(AIMessage(content=reply))
        return {"reply": reply, "suggestions": self._suggest_followups(user_message, reply)}

    def reset(self):
        self._history = []

    def _build_system_prompt(self, summary, first_report, second_opinion, meta):
        bp   = summary.get("band_power", {})
        rel  = summary.get("band_power_relative", {})
        evs  = summary.get("epileptiform_events", [])
        risk = summary.get("seizure_risk", "unknown")
        band_lines = "\n".join(f"  {b}: {bp[b]:.4e} µV² ({rel.get(b,0)*100:.1f}%)" for b in bp)
        event_summary = f"{len(evs)} events detected" if evs else "No epileptiform events detected"
        patient_block = ""
        if meta:
            patient_block = f"\nPATIENT: ID={meta.get('patient_id','?')}, Gender={meta.get('patient_gender','?')}, DOB={meta.get('patient_birthdate','?')}"
        return f"""You are a clinical EEG assistant for NeuroSim Lab.
Ground all answers in the data below. Be concise (3-5 sentences).
Never fabricate numbers. State uncertainty clearly.

DATA CONTEXT{patient_block}
Signal: {summary.get('channels')} ch, {summary.get('duration_sec')}s, {summary.get('sampling_rate')} Hz
Band power:\n{band_lines}
Seizure risk: {risk.upper()} | Events: {event_summary}
Bad channels: {', '.join(summary.get('bad_channels',[]) or ['none'])}

REPORT EXCERPT:
{first_report[:1800]}{'...' if len(first_report)>1800 else ''}"""

    def _suggest_followups(self, user_msg, reply) -> list:
        try:
            resp = self.llm.invoke([
                SystemMessage(content="Suggest 3 short clinical EEG follow-up questions. One per line, no numbering."),
                HumanMessage(content=f"User: {user_msg[:200]}\nAssistant: {reply[:300]}"),
            ])
            return [l.strip() for l in resp.content.strip().split("\n") if l.strip()][:3]
        except Exception:
            return ["What are the differential diagnoses?","Is this finding clinically significant?","What follow-up tests are recommended?"]
