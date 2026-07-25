

from __future__ import annotations
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()


class ExplainAgent:
    def __init__(self, model_name: str = "llama-3.3-70b-versatile"):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not found. Check your .env file.")
        self.llm = ChatGroq(model=model_name, groq_api_key=api_key, max_tokens=2000)

    def generate_report(self, eeg_summary: dict, patient_metadata: dict | None = None) -> str:
        patient_block = self._format_patient_context(patient_metadata) if patient_metadata else "Patient details: not provided."
        risk        = eeg_summary.get("seizure_risk", "unknown")
        events      = eeg_summary.get("epileptiform_events", [])
        n_spikes    = sum(1 for e in events if e["type"] in ("spike", "sharp_wave"))
        n_rhythmic  = sum(1 for e in events if e["type"] == "rhythmic_ictal_burst")
        n_asymmetry = sum(1 for e in events if e["type"] == "focal_asymmetry")
        seizure_block = (
            f"Seizure risk level: {risk.upper()}\n"
            f"  Spikes / sharp waves: {n_spikes}\n"
            f"  Rhythmic ictal bursts: {n_rhythmic}\n"
            f"  Focal asymmetries: {n_asymmetry}\n"
        )
        bad_chs = eeg_summary.get("bad_channels", [])
        bad_ch_block = (
            f"NOTE — Bad channels excluded: {', '.join(bad_chs)}."
            if bad_chs else "All channels passed quality checks."
        )
        iaf = eeg_summary.get("alpha_peak_freq")
        iaf_line = f"Individual Alpha Frequency (IAF): {iaf} Hz" if iaf else "IAF: not detectable"

        prompt = f"""
You are a board-certified neurologist specialising in EEG interpretation.
Write a professional, medically accurate EEG report for a clinician audience.

PATIENT & RECORDING INFORMATION
{patient_block}

EEG SIGNAL SUMMARY
Channels: {eeg_summary.get('channels')} | Duration: {eeg_summary.get('duration_sec')}s | Rate: {eeg_summary.get('sampling_rate')} Hz
Mean amplitude: {eeg_summary.get('mean_activity'):.6f} µV | {iaf_line}

Frequency band power (absolute µV²):
{self._format_band_power(eeg_summary)}

Relative band power (%):
{self._format_relative_bands(eeg_summary)}

Total peaks detected: {eeg_summary.get('peaks_detected')}
ICA components removed: {len(eeg_summary.get('ica_excluded', []))}
Channel quality: {bad_ch_block}

EPILEPTIFORM & SEIZURE ANALYSIS
{seizure_block}

REQUIRED REPORT SECTIONS:
**1. Summary of Findings**
**2. Interpretation**
**3. Clinical Impression**
**4. Recommendations**

Tone: professional, concise — no generic filler phrases.
Write as if this will be placed in the patient's official medical record.
"""
        response = self.llm.invoke([
            SystemMessage(content="You are an experienced neurologist writing EEG reports for clinical use."),
            HumanMessage(content=prompt),
        ])
        return response.content

    def _format_patient_context(self, meta: dict) -> str:
        lines = []
        for k, label in [("patient_id","Patient ID"),("patient_gender","Gender"),("patient_birthdate","DOB"),("start_date","Recording date"),("record_duration_seconds","Duration"),("num_channels","Channels")]:
            if meta.get(k): lines.append(f"{label}: {meta[k]}")
        return "\n".join(lines) if lines else "No patient metadata available."

    def _format_band_power(self, s: dict) -> str:
        return "\n".join(f"  {b:<8}: {v:.4e} µV²" for b, v in s.get("band_power", {}).items())

    def _format_relative_bands(self, s: dict) -> str:
        return "\n".join(f"  {b:<8}: {v*100:.1f}%" for b, v in s.get("band_power_relative", {}).items())
