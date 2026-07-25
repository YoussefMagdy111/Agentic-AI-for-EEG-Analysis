# Agentic-AI-for-EEG-Analysis
NeuroLab — AI-powered clinical EEG analysis platform. Automated signal processing, LLM-generated clinical reports, conversational AI chat, sleep staging, and longitudinal patient history comparison. Built with FastAPI, MNE-Python, LangChain, and LLaMA-3.3-70b via Groq.

<img width="580" height="232" alt="image" src="https://github.com/user-attachments/assets/bd5e8b39-8978-438f-bb84-449297872f88" />



## 🏗️ System Architecture

The diagram above illustrates NeuroLab's full-stack architecture across five 
Agile delivery sprints, from the core EEG signal processing pipeline through 
to production deployment. The system is organised into four horizontal layers:

- **Sprint Layer** — incremental feature delivery across 5 sprints (Core Signal → 
  AI Reports → Chat + UX → Auth + DB → Production)
- **Shared Data & Services Layer** — message bus, ETL processing, cache, and 
  monitoring infrastructure
- **Data Storage Layer** — multi-store persistence including time-series EEG data, 
  AI reports store, interaction store, user sessions, and PDF artefacts
- **Platform & Infrastructure Layer** — containerised deployment via Docker, 
  CI/CD via GitHub Actions, secrets management, and backup systems
  <img width="498" height="276" alt="image" src="https://github.com/user-attachments/assets/3daccd49-d360-4f56-82a5-afd7a582dd3a" />
## 🗄️ Database Schema

The entity-relationship diagram above illustrates NeuroLab's **four-table SQLite 
schema**, designed to support multi-patient, multi-session longitudinal EEG analysis 
under a secure multi-user authentication model.

| Table | Purpose |
|-------|---------|
| `users` | Clinician accounts with bcrypt-hashed passwords and role-based access control |
| `patients` | Patient registry linked to the creating clinician via `owner_id` (FK) |
| `eeg_sessions` | Full EEG analysis results — stores signal summary as JSON, LLM report as text, and key scalar metrics as indexed columns |
| `compare_groups` | Longitudinal comparison records linking multiple sessions for trend analysis |

### Key Design Decisions
- **1:N users → patients** — each clinician owns their own patient records; data isolation enforced at query level
- **1:N patients → eeg_sessions** — unlimited EEG sessions per patient with full history retention
- **1:N patients → compare_groups** — multiple longitudinal comparisons can be saved per patient
- **JSON columns** (`eeg_summary`, `patient_metadata`) store complex nested data without over-normalisation
- **Scalar shadowing** — key metrics (`seizure_risk`, `duration_sec`, `n_events`) are stored both inside JSON and as indexed columns for fast list-view queries
- **Cascade deletion** — deleting a patient automatically removes all associated sessions and comparisons
- **ORM abstraction** via SQLAlchemy — switching to PostgreSQL requires only a one-line `DATABASE_URL` change
- <img width="507" height="81" alt="image" src="https://github.com/user-attachments/assets/14e2490c-978d-463d-89a1-89ff94d42c82" />
## ⚡ EEG Signal Processing Pipeline

The diagram above illustrates NeuroLab's **six-stage deterministic signal 
processing pipeline**, executed sequentially by the `EEGAgent` for every 
uploaded EDF recording.

| Stage | Operation | Parameter | Purpose |
|-------|-----------|-----------|---------|
| **Stage 1** | Load & Resample | 256 Hz cap | Normalise sampling rate; prevent memory exhaustion on high-density recordings |
| **Stage 2** | Band-pass Filter | 0.5–100 Hz | Remove DC drift and high-frequency noise using zero-phase FIR filter |
| **Stage 3** | Bad Channel Detection | Variance > 5× median | Automatically exclude corrupted or disconnected electrodes from analysis |
| **Stage 4** | ICA Artefact Removal | FastICA 20 components | Separate and remove eye-blink, muscle, and cardiac artefacts from neural signal |
| **Stage 5** | Band Power Extraction | Welch 4s windows | Compute Delta, Theta, Alpha, Beta, and Gamma band powers via Welch's PSD method |
| **Stage 6** | Epileptiform Detection | 3.5σ spike threshold | Identify spikes, sharp waves, rhythmic ictal bursts, and focal asymmetries |

> **Design principle:** All six stages are deterministic and mathematically 
> auditable — no machine learning is involved in the signal processing pipeline. 
> This ensures reproducible, transparent results suitable for clinical decision support.
>
> ## 🚀 Getting Started

### Prerequisites

Before running NeuroLab, make sure you have the following installed:

| Requirement | Version | Download |
|-------------|---------|----------|
| Python | 3.10 or 3.11 | [python.org](https://python.org) |
| Git | Latest | [git-scm.com](https://git-scm.com) |
| Chrome or Edge | Latest | For voice input feature |

> ⚠️ Python 3.12 is not fully supported by YASA (sleep staging). Use 3.10 or 3.11.

---

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/NeuroLab.git
cd NeuroLab
```

---

### 2️⃣ Create a Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate it — Windows
venv\Scripts\activate

# Activate it — Mac / Linux
source venv/bin/activate
```

> You should see `(venv)` at the start of your terminal line.

---

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

> This takes 3–10 minutes the first time. It installs MNE-Python, LangChain,
> FastAPI, YASA, ChromaDB, and all other dependencies.

---

### 4️⃣ Configure Environment Variables

```bash
# Copy the example file
cp .env.example .env
```

Open `.env` and fill in your values:

```env
GROQ_API_KEY=gsk_y

