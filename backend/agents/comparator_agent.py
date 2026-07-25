

from __future__ import annotations
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()


class ComparatorAgent:
    def __init__(self, model_name: str = "llama-3.3-70b-versatile"):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not found. Check your .env file.")
        self.llm = ChatGroq(model=model_name, groq_api_key=api_key, max_tokens=2000, temperature=0.3)

    def compare(self, sessions: list[dict]) -> dict:
        if len(sessions) < 2:
            return {"error": "Need at least 2 sessions to compare."}

        metrics_table = []
        for s in sessions:
            summ = s["summary"]
            rel  = summ.get("band_power_relative", {})
            metrics_table.append({
                "label":        s["label"],
                "seizure_risk": summ.get("seizure_risk", "unknown"),
                "duration_sec": summ.get("duration_sec", 0),
                "peaks":        summ.get("peaks_detected", 0),
                "iaf":          summ.get("alpha_peak_freq"),
                "bad_channels": len(summ.get("bad_channels", [])),
                "events":       len(summ.get("epileptiform_events", [])),
                "delta_pct":    round((rel.get("Delta", 0)) * 100, 1),
                "theta_pct":    round((rel.get("Theta", 0)) * 100, 1),
                "alpha_pct":    round((rel.get("Alpha", 0)) * 100, 1),
                "beta_pct":     round((rel.get("Beta",  0)) * 100, 1),
                "gamma_pct":    round((rel.get("Gamma", 0)) * 100, 1),
            })

        # Risk trend
        risk_map   = {"low": 0, "moderate": 1, "high": 2, "unknown": 0}
        risk_vals  = [risk_map.get(m["seizure_risk"], 0) for m in metrics_table]
        if risk_vals[-1] > risk_vals[0]:   risk_trend = "worsening"
        elif risk_vals[-1] < risk_vals[0]: risk_trend = "improving"
        else:                              risk_trend = "stable"

        # Band shifts
        bands = ["delta_pct","theta_pct","alpha_pct","beta_pct","gamma_pct"]
        band_labels = {"delta_pct":"Delta","theta_pct":"Theta","alpha_pct":"Alpha","beta_pct":"Beta","gamma_pct":"Gamma"}
        band_shifts = {}
        for b in bands:
            diff = metrics_table[-1][b] - metrics_table[0][b]
            direction = "↑ increased" if diff > 2 else ("↓ decreased" if diff < -2 else "→ stable")
            band_shifts[band_labels[b]] = {"direction": direction, "diff": round(diff, 1), "first": metrics_table[0][b], "last": metrics_table[-1][b]}

        # New anomalies
        first_types = set(e.get("type") for e in sessions[0]["summary"].get("epileptiform_events", []))
        last_types  = set(e.get("type") for e in sessions[-1]["summary"].get("epileptiform_events", []))
        new_anomalies = list(last_types - first_types)

        # Build AI prompt
        sessions_text = ""
        for i, m in enumerate(metrics_table):
            sessions_text += f"\nSession {i+1}: {m['label']}\n  Risk: {m['seizure_risk'].upper()} | Duration: {m['duration_sec']}s | Events: {m['events']} | IAF: {m['iaf'] or 'N/A'} Hz\n  Delta={m['delta_pct']}%  Theta={m['theta_pct']}%  Alpha={m['alpha_pct']}%  Beta={m['beta_pct']}%  Gamma={m['gamma_pct']}%\n"

        band_shift_text = "\n".join(
            f"  {b}: {v['direction']} ({v['first']}% → {v['last']}%, Δ{v['diff']:+.1f}%)"
            for b, v in band_shifts.items()
        )

        prompt = f"""You are a clinical neurologist reviewing longitudinal EEG data for the same patient across {len(sessions)} sessions.

SESSION DATA (chronological):
{sessions_text}

COMPUTED TRENDS:
Overall seizure risk trend: {risk_trend.upper()}
New anomaly types in latest vs first: {new_anomalies or 'none'}
Band power shifts:
{band_shift_text}

Write a professional longitudinal EEG trend report with these sections:
**1. Longitudinal Summary** — How has the EEG changed? Be specific about band shifts.
**2. Seizure Risk Trajectory** — Is risk increasing, stable, or improving? What drives this?
**3. Notable Changes** — Flag new findings absent in earlier sessions.
**4. Clinical Recommendation** — What should the clinician do next?

Tone: professional, concise, evidence-based. Write for the patient's medical record.
"""
        response = self.llm.invoke([
            SystemMessage(content="You are a neurologist writing longitudinal EEG trend reports. Be specific and data-driven."),
            HumanMessage(content=prompt),
        ])

        return {
            "trend_report":  response.content,
            "risk_trend":    risk_trend,
            "band_shifts":   band_shifts,
            "new_anomalies": new_anomalies,
            "metrics_table": metrics_table,
        }
