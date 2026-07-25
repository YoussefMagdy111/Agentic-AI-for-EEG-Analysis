

from __future__ import annotations

import io
from datetime import datetime
from typing import Optional

from PIL import Image
from reportlab.lib               import colors
from reportlab.lib.pagesizes     import A4
from reportlab.lib.styles        import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units         import cm
from reportlab.lib.enums         import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.platypus          import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, Image as RLImage, PageBreak, KeepTogether,
)
from reportlab.platypus.flowables import Flowable
from reportlab.graphics.shapes   import (
    Drawing, Circle, Path, String, Line, Rect, Group
)
from reportlab.graphics          import renderPDF

# ── Colours ───────────────────────────────────────────────────────────────────
NAVY   = colors.HexColor("#0D1B2A")
TEAL   = colors.HexColor("#1B6CA8")
LIGHT  = colors.HexColor("#E8F4FD")
WHITE  = colors.white
GRAY   = colors.HexColor("#6C757D")
RED    = colors.HexColor("#C0392B")
AMBER  = colors.HexColor("#E67E22")
GREEN  = colors.HexColor("#27AE60")
ORANGE = colors.HexColor("#E67E22")

RISK_COLOR = {"low": GREEN, "moderate": AMBER, "high": RED}

BAND_BG = {
    "Delta":"#E8F4FB","Theta":"#EAF9EA",
    "Alpha":"#FEF9EE","Beta":"#FEF0EE","Gamma":"#F5EEF8",
}


# ══════════════════════════════════════════════════════════════════════════════
#  LOGO FLOWABLE — drawn with ReportLab graphics, no external file needed
# ══════════════════════════════════════════════════════════════════════════════
class NeuroSimLogo(Flowable):
    """
    Renders the NeuroSim Lab logo inline using ReportLab vector graphics.
    Brain circle + EEG wave + text.
    Width = available page width, Height = 60pt
    """

    def __init__(self, width=None, height=60):
        super().__init__()
        self._w = width
        self._h = height

    def wrap(self, availW, availH):
        self._w = self._w or availW
        return self._w, self._h

    def draw(self):
        c = self.canv
        c.saveState()

        # ── Brain circle background ───────────────────────────────────────────
        cx, cy, r = 30, self._h / 2, 24
        c.setFillColor(LIGHT)
        c.setStrokeColor(TEAL)
        c.setLineWidth(1)
        c.circle(cx, cy, r, fill=1, stroke=1)

        # ── EEG waveform through circle ───────────────────────────────────────
        c.setStrokeColor(TEAL)
        c.setLineWidth(1.8)
        c.setLineCap(1)
        p = c.beginPath()
        wave_pts = [
            (8,cy), (12,cy), (14,cy-8), (16,cy+8), (18,cy-4),
            (20,cy+4), (22,cy-2), (24,cy+2), (26,cy-1), (28,cy+1),
            (30,cy-1), (32,cy+2), (34,cy-2), (36,cy+4), (38,cy-4),
            (40,cy+8), (42,cy-8), (44,cy), (48,cy), (52,cy)
        ]
        p.moveTo(*wave_pts[0])
        for pt in wave_pts[1:]:
            p.lineTo(*pt)
        c.drawPath(p, stroke=1, fill=0)

        # ── Pulse dot ─────────────────────────────────────────────────────────
        c.setFillColor(TEAL)
        c.circle(cx, cy, 3, fill=1, stroke=0)

        # ── Electrode dots ────────────────────────────────────────────────────
        c.setFillColor(ORANGE)
        for ex, ey in [(20,cy+18),(30,cy+22),(40,cy+18),(46,cy),(40,cy-18),(20,cy-18),(14,cy)]:
            c.circle(ex, ey, 1.8, fill=1, stroke=0)

        # ── Text: NeuroSim ────────────────────────────────────────────────────
        c.setFillColor(NAVY)
        c.setFont("Helvetica-Bold", 22)
        c.drawString(62, cy + 4, "NeuroLab")

        c.setFillColor(TEAL)
        c.setFont("Helvetica-Bold", 22)
        c.drawString(62 + c.stringWidth("NeuroLab", "Helvetica-Bold", 22) + 4,
                     cy + 4, "Lab")

        # ── Subtitle ──────────────────────────────────────────────────────────
        c.setFillColor(GRAY)
        c.setFont("Helvetica", 8)
        c.drawString(63, cy - 10, "AI-POWERED CLINICAL EEG ANALYSIS PLATFORM")

        # ── Accent line ───────────────────────────────────────────────────────
        c.setStrokeColor(TEAL)
        c.setLineWidth(0.5)
        c.line(63, cy - 14, 300, cy - 14)

        c.restoreState()


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION HEADER
# ══════════════════════════════════════════════════════════════════════════════
class SectionHeader(Flowable):
    def __init__(self, text, bg=TEAL, width=None, height=22):
        super().__init__()
        self._text = text; self._bg = bg
        self._h = height; self._w = width

    def wrap(self, availW, availH):
        self._w = self._w or availW
        return self._w, self._h

    def draw(self):
        c = self.canv
        c.setFillColor(self._bg)
        c.rect(0, 0, self._w, self._h, fill=1, stroke=0)
        c.setFillColor(WHITE)
        c.setFont("Helvetica-Bold", 10)
        c.drawString(8, 6, self._text.upper())


# ══════════════════════════════════════════════════════════════════════════════
#  STYLES
# ══════════════════════════════════════════════════════════════════════════════
def _build_styles():
    base = getSampleStyleSheet()
    return {
        "title":    ParagraphStyle("title",    parent=base["Title"],   fontSize=18, textColor=NAVY, spaceAfter=4, fontName="Helvetica-Bold"),
        "subtitle": ParagraphStyle("subtitle", parent=base["Normal"],  fontSize=11, textColor=TEAL, spaceAfter=2),
        "h2":       ParagraphStyle("h2",       parent=base["Heading2"],fontSize=13, textColor=NAVY, spaceBefore=14, spaceAfter=4, fontName="Helvetica-Bold"),
        "h3":       ParagraphStyle("h3",       parent=base["Heading3"],fontSize=11, textColor=TEAL, spaceBefore=8,  spaceAfter=2, fontName="Helvetica-Bold"),
        "body":     ParagraphStyle("body",     parent=base["Normal"],  fontSize=10, textColor=NAVY, leading=15, alignment=TA_JUSTIFY),
        "caption":  ParagraphStyle("caption",  parent=base["Normal"],  fontSize=8,  textColor=GRAY, alignment=TA_CENTER, fontName="Helvetica-Oblique"),
        "warning":  ParagraphStyle("warning",  parent=base["Normal"],  fontSize=10, textColor=RED,  fontName="Helvetica-Bold"),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  PDF BUILDER
# ══════════════════════════════════════════════════════════════════════════════
class PDFReportBuilder:

    def __init__(self):
        self.styles = _build_styles()

    def build(
        self,
        eeg_summary: dict,
        llm_report: str,
        patient_metadata: Optional[dict] = None,
        scientific_context: Optional[str] = None,
        chat_history: Optional[list[dict]] = None,
    ) -> bytes:
        buf = io.BytesIO()
        doc = SimpleDocTemplate(
            buf, pagesize=A4,
            leftMargin=2*cm, rightMargin=2*cm,
            topMargin=3*cm, bottomMargin=2*cm,
            title="NeuroLab Lab EEG Report",
        )

        story = []
        story += self._cover(eeg_summary, patient_metadata)
        story += self._patient_section(patient_metadata)
        story += self._signal_metrics(eeg_summary)
        story += self._band_power_table(eeg_summary)
        story += self._seizure_section(eeg_summary)
        story += self._psd_plot(eeg_summary)
        story += self._channel_table(eeg_summary)
        story += self._llm_report_section(llm_report)
        if scientific_context:
            story += self._scientific_section(scientific_context)
        if chat_history:
            story += self._chat_section(chat_history)
        story += self._disclaimer()

        doc.build(story, onFirstPage=self._header_footer,
                  onLaterPages=self._header_footer)
        buf.seek(0)
        return buf.read()

    # ── Page header & footer ──────────────────────────────────────────────────
    def _header_footer(self, canvas, doc):
        canvas.saveState()
        w, h = A4

        # Header bar (navy)
        canvas.setFillColor(NAVY)
        canvas.rect(0, h - 1.8*cm, w, 1.8*cm, fill=1, stroke=0)

        # Logo in header
        canvas.setFillColor(WHITE)
        canvas.setFont("Helvetica-Bold", 13)
        canvas.drawString(1.5*cm, h - 1.2*cm, "NeuroLab")
        canvas.setFillColor(TEAL)
        canvas.drawString(1.5*cm + canvas.stringWidth("NeuroLab","Helvetica-Bold",13) + 3,
                          h - 1.2*cm, "Lab")
        canvas.setFillColor(colors.HexColor("#7a9bb5"))
        canvas.setFont("Helvetica", 8)
        canvas.drawString(1.5*cm, h - 1.55*cm, "AI-Powered Clinical EEG Analysis")

        # Date on right
        canvas.setFillColor(WHITE)
        canvas.setFont("Helvetica", 8)
        canvas.drawRightString(w - 1.5*cm, h - 1.2*cm,
                               datetime.now().strftime("%Y-%m-%d"))

        # Footer
        canvas.setFillColor(GRAY)
        canvas.setFont("Helvetica-Oblique", 7)
        canvas.drawCentredString(
            w / 2, 0.8*cm,
            f"CONFIDENTIAL — NeuroLab Automated Analysis — Page {doc.page}"
        )
        canvas.restoreState()

    # ── Cover ─────────────────────────────────────────────────────────────────
    def _cover(self, summary, meta):
        S = self.styles
        risk       = summary.get("seizure_risk","unknown")
        risk_color = RISK_COLOR.get(risk, GRAY)
        patient_id = (meta or {}).get("patient_id","N/A")
        rec_date   = (meta or {}).get("start_date", datetime.now().strftime("%Y-%m-%d"))

        items = [
            Spacer(1, 0.5*cm),
            NeuroSimLogo(),
            Spacer(1, 0.5*cm),
            HRFlowable(width="100%", thickness=2, color=TEAL, spaceAfter=10),
            Paragraph("EEG Analysis Report", S["title"]),
            Spacer(1, 0.3*cm),
        ]

        tbl_data = [
            ["Patient ID", "Recording Date", "Seizure Risk"],
            [
                Paragraph(f"<b>{patient_id}</b>", S["body"]),
                Paragraph(f"<b>{rec_date}</b>",   S["body"]),
                Paragraph(f"<b>{risk.upper()}</b>",S["body"]),
            ],
        ]
        tbl = Table(tbl_data, colWidths=["33%","33%","34%"])
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0,0),(-1,0), LIGHT),
            ("FONTNAME",   (0,0),(-1,0), "Helvetica-Bold"),
            ("FONTSIZE",   (0,0),(-1,-1), 9),
            ("TEXTCOLOR",  (0,0),(-1,0), NAVY),
            ("ALIGN",      (0,0),(-1,-1), "CENTER"),
            ("VALIGN",     (0,0),(-1,-1), "MIDDLE"),
            ("GRID",       (0,0),(-1,-1), 0.5, colors.HexColor("#BDD7EE")),
            ("TOPPADDING", (0,0),(-1,-1), 8),
            ("BOTTOMPADDING",(0,0),(-1,-1), 8),
        ]))
        items += [tbl, Spacer(1, 0.5*cm)]
        return items

    # ── Patient ───────────────────────────────────────────────────────────────
    def _patient_section(self, meta):
        if not meta: return []
        S = self.styles
        items = [SectionHeader("Patient & Recording Information"), Spacer(1,0.3*cm)]
        field_map = [
            ("patient_id","Patient ID"),("patient_gender","Gender"),
            ("patient_birthdate","Date of Birth"),("start_date","Recording Date"),
            ("start_time","Recording Time"),("record_duration_seconds","Duration (s)"),
            ("num_channels","Channels in File"),
        ]
        rows = [[Paragraph(f"<b>{label}</b>",S["body"]), Paragraph(str(meta.get(key,"")),S["body"])]
                for key, label in field_map if meta.get(key)]
        if rows:
            tbl = Table(rows, colWidths=["40%","60%"])
            tbl.setStyle(TableStyle([
                ("GRID",(0,0),(-1,-1),0.3,colors.HexColor("#BDD7EE")),
                ("ROWBACKGROUNDS",(0,0),(-1,-1),[WHITE,LIGHT]),
                ("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5),
                ("LEFTPADDING",(0,0),(-1,-1),8),
            ]))
            items.append(tbl)
        items.append(Spacer(1,0.4*cm))
        return items

    # ── Signal metrics ────────────────────────────────────────────────────────
    def _signal_metrics(self, summary):
        S = self.styles
        items = [SectionHeader("Signal Metrics Overview"), Spacer(1,0.3*cm)]
        iaf     = summary.get("alpha_peak_freq")
        bad_chs = summary.get("bad_channels",[])
        data = [
            ["Metric","Value"],
            ["Channels analysed",    str(summary.get("channels","N/A"))],
            ["Duration",             f"{summary.get('duration_sec','N/A')} s"],
            ["Sampling rate",        f"{summary.get('sampling_rate','N/A')} Hz"],
            ["Mean amplitude",       f"{summary.get('mean_activity',0):.6f} µV"],
            ["Total peaks",          str(summary.get("peaks_detected","N/A"))],
            ["ICA components removed",str(len(summary.get("ica_excluded",[])))],
            ["IAF",                  f"{iaf} Hz" if iaf else "Not detectable"],
            ["Bad channels",         ", ".join(bad_chs) if bad_chs else "None"],
        ]
        tbl = Table(data, colWidths=["55%","45%"])
        tbl.setStyle(TableStyle([
            ("BACKGROUND",(0,0),(-1,0),NAVY),("TEXTCOLOR",(0,0),(-1,0),WHITE),
            ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTSIZE",(0,0),(-1,-1),9),
            ("GRID",(0,0),(-1,-1),0.3,colors.HexColor("#BDD7EE")),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[WHITE,LIGHT]),
            ("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5),
            ("LEFTPADDING",(0,0),(-1,-1),8),
        ]))
        items += [tbl, Spacer(1,0.4*cm)]
        return items

    # ── Band power ────────────────────────────────────────────────────────────
    def _band_power_table(self, summary):
        S = self.styles
        items = [SectionHeader("Frequency Band Power"), Spacer(1,0.3*cm)]
        bp  = summary.get("band_power",{})
        rel = summary.get("band_power_relative",{})
        ranges = {"Delta":"0.5–4 Hz","Theta":"4–8 Hz","Alpha":"8–13 Hz","Beta":"13–30 Hz","Gamma":"30–100 Hz"}
        rows = [["Band","Frequency Range","Absolute Power (µV²)","Relative (%)"]]
        for band in ["Delta","Theta","Alpha","Beta","Gamma"]:
            rows.append([band, ranges.get(band,""), f"{bp.get(band,0):.4e}", f"{rel.get(band,0)*100:.1f}%"])
        tbl = Table(rows, colWidths=["18%","22%","35%","25%"])
        style = [
            ("BACKGROUND",(0,0),(-1,0),NAVY),("TEXTCOLOR",(0,0),(-1,0),WHITE),
            ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTSIZE",(0,0),(-1,-1),9),
            ("ALIGN",(1,0),(-1,-1),"CENTER"),
            ("GRID",(0,0),(-1,-1),0.3,colors.HexColor("#BDD7EE")),
            ("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5),
            ("LEFTPADDING",(0,0),(-1,-1),8),
        ]
        for row_idx, band in enumerate(["Delta","Theta","Alpha","Beta","Gamma"],start=1):
            style.append(("BACKGROUND",(0,row_idx),(-1,row_idx),colors.HexColor(BAND_BG[band])))
        tbl.setStyle(TableStyle(style))
        items += [tbl, Spacer(1,0.4*cm)]
        return items

    # ── Seizure ───────────────────────────────────────────────────────────────
    def _seizure_section(self, summary):
        S = self.styles
        risk   = summary.get("seizure_risk","unknown")
        events = summary.get("epileptiform_events",[])
        items  = [SectionHeader("Epileptiform & Seizure Analysis", bg=RISK_COLOR.get(risk,GRAY)),
                  Spacer(1,0.3*cm)]
        items.append(Paragraph(f"<b>Seizure Risk: {risk.upper()}</b>", S["body"]))
        items.append(Spacer(1,0.2*cm))
        if not events:
            items.append(Paragraph("No epileptiform events detected.", S["body"]))
        else:
            header = ["Type","Channel","Time (s)","Amplitude (µV)","Width (ms)"]
            rows   = [header]
            for ev in events[:50]:
                rows.append([
                    ev.get("type",""), ev.get("channel",""),
                    str(ev.get("time_sec","—")),
                    str(round(ev["amplitude"],6)) if ev.get("amplitude") else "—",
                    str(ev.get("width_ms","—")),
                ])
            tbl = Table(rows, colWidths=["22%","20%","15%","22%","21%"])
            tbl.setStyle(TableStyle([
                ("BACKGROUND",(0,0),(-1,0),NAVY),("TEXTCOLOR",(0,0),(-1,0),WHITE),
                ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTSIZE",(0,0),(-1,-1),8),
                ("GRID",(0,0),(-1,-1),0.3,colors.HexColor("#BDD7EE")),
                ("ROWBACKGROUNDS",(0,1),(-1,-1),[WHITE,colors.HexColor("#FEF0EE")]),
                ("TOPPADDING",(0,0),(-1,-1),4),("BOTTOMPADDING",(0,0),(-1,-1),4),
                ("LEFTPADDING",(0,0),(-1,-1),6),("ALIGN",(2,0),(-1,-1),"CENTER"),
            ]))
            items.append(tbl)
        items.append(Spacer(1,0.4*cm))
        return items

    # ── PSD plot ──────────────────────────────────────────────────────────────
    def _psd_plot(self, summary):
        S = self.styles
        png = summary.get("psd_png")
        if not png: return []
        items = [SectionHeader("Signal Analysis Plots"), Spacer(1,0.3*cm)]
        buf = io.BytesIO(png)
        pil = Image.open(buf)
        ow, oh = pil.size
        tw   = 15*cm
        th   = oh * (tw / ow)
        buf.seek(0)
        items += [RLImage(buf, width=tw, height=th),
                  Paragraph("Figure 1. PSD analysis, band power, epoch timeline, and IAF.", S["caption"]),
                  Spacer(1,0.4*cm)]
        return items

    # ── Channel table ─────────────────────────────────────────────────────────
    def _channel_table(self, summary):
        S = self.styles
        ch_stats = summary.get("channel_stats",[])
        if not ch_stats: return []
        items = [SectionHeader("Per-Channel Statistics (top 20)"), Spacer(1,0.3*cm)]
        bad_set = set(summary.get("bad_channels",[]))
        header  = ["Channel","Mean (µV)","Std Dev (µV)","Peaks","Quality"]
        rows    = [header]
        for stat in ch_stats[:20]:
            rows.append([stat["channel"], f"{stat['mean']:.4e}", f"{stat['std']:.4e}",
                         str(stat["peaks"]), "BAD" if stat["channel"] in bad_set else "OK"])
        tbl = Table(rows, colWidths=["20%","22%","22%","15%","21%"])
        tbl.setStyle(TableStyle([
            ("BACKGROUND",(0,0),(-1,0),NAVY),("TEXTCOLOR",(0,0),(-1,0),WHITE),
            ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTSIZE",(0,0),(-1,-1),8),
            ("GRID",(0,0),(-1,-1),0.3,colors.HexColor("#BDD7EE")),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[WHITE,LIGHT]),
            ("TOPPADDING",(0,0),(-1,-1),4),("BOTTOMPADDING",(0,0),(-1,-1),4),
            ("LEFTPADDING",(0,0),(-1,-1),6),("ALIGN",(1,0),(-1,-1),"CENTER"),
        ]))
        items += [tbl, Spacer(1,0.4*cm)]
        return items

    # ── LLM report ────────────────────────────────────────────────────────────
    def _llm_report_section(self, report):
        S = self.styles
        items = [PageBreak(), SectionHeader("AI-Generated Clinical Report"), Spacer(1,0.4*cm)]
        for line in report.split("\n"):
            stripped = line.strip()
            if not stripped:
                items.append(Spacer(1,0.15*cm))
            elif stripped.startswith("**") and stripped.endswith("**"):
                items.append(Paragraph(stripped.strip("*"), S["h3"]))
            elif stripped.startswith("- ") or stripped.startswith("• "):
                items.append(Paragraph("&bull; " + stripped[2:], S["body"]))
            else:
                items.append(Paragraph(stripped, S["body"]))
        items.append(Spacer(1,0.4*cm))
        return items

    # ── Scientific context ────────────────────────────────────────────────────
    def _scientific_section(self, context):
        S = self.styles
        items = [SectionHeader("Scientific Context (Knowledge Base)"), Spacer(1,0.3*cm)]
        for para in context.split("\n\n"):
            if para.strip():
                items += [Paragraph(para.strip(), S["body"]), Spacer(1,0.2*cm)]
        return items

    # ── Chat history (NEW) ────────────────────────────────────────────────────
    def _chat_section(self, chat_history: list[dict]):
        S = self.styles
        items = [PageBreak(), SectionHeader("Clinical Discussion — Chat History"),
                 Spacer(1,0.3*cm),
                 Paragraph("The following is a record of the clinician's Q&A session "
                            "with the NeuroLab AI assistant regarding this report.",
                            S["body"]),
                 Spacer(1,0.4*cm)]

        for msg in chat_history:
            role = msg.get("role","")
            content = msg.get("content","")
            if role == "user":
                items.append(Paragraph("<b>Clinician:</b>", S["h3"]))
                items.append(Paragraph(content, S["body"]))
            else:
                items.append(Paragraph("<b>NeuroLab Assistant:</b>", S["h3"]))
                items.append(Paragraph(content, S["body"]))
            items.append(Spacer(1,0.25*cm))

        return items

    # ── Disclaimer ────────────────────────────────────────────────────────────
    def _disclaimer(self):
        S = self.styles
        return [
            HRFlowable(width="100%", thickness=1, color=TEAL),
            Spacer(1,0.2*cm),
            Paragraph(
                f"DISCLAIMER: This report is generated by NeuroLab, an automated AI system. "
                f"It is intended to assist — not replace — clinical judgement. All findings must be "
                f"reviewed by a qualified neurologist before any clinical decision is made. "
                f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}.",
                S["caption"],
            ),
        ]


# ══════════════════════════════════════════════════════════════════════════════
#  CONVENIENCE FUNCTION
# ══════════════════════════════════════════════════════════════════════════════
def generate_pdf_report(
    eeg_summary: dict,
    llm_report: str,
    patient_metadata: Optional[dict] = None,
    scientific_context: Optional[str] = None,
    chat_history: Optional[list[dict]] = None,
) -> bytes:
    """Top-level helper. Returns PDF bytes for st.download_button()."""
    return PDFReportBuilder().build(
        eeg_summary=eeg_summary,
        llm_report=llm_report,
        patient_metadata=patient_metadata,
        scientific_context=scientific_context,
        chat_history=chat_history,
    )
