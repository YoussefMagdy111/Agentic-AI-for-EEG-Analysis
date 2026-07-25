# 🧠 NeuroLab

**AI-Powered Clinical EEG Analysis Platform**

NeuroSim Lab is a full-stack clinical EEG analysis platform that combines signal processing, large language models, and a modern web interface to help neurologists analyze EEG recordings, generate clinical reports, compare patient history, and interact with findings through an AI chatbot.

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🔬 **EEG Signal Analysis** | Band power, ICA artifact removal, epileptiform event detection, seizure risk scoring |
| 📄 **AI Clinical Reports** | LLaMA-3.3-70b generates structured clinical reports grounded in signal data |
| 💬 **AI Chat** | Conversational agent lets clinicians ask follow-up questions about the report |
| 🎤 **Voice Input** | Hands-free chat using the browser's built-in Web Speech API |
| 💡 **Smart Suggestions** | Contextual follow-up questions generated from the actual EEG findings |
| 📈 **History Comparator** | Compare multiple EEG sessions from the same patient to detect longitudinal trends |
| 😴 **Sleep Staging** | Automatic sleep stage classification (YASA ML or rule-based fallback) |
| 🧬 **RAG Knowledge Base** | Upload research papers and ground AI responses in published literature |
| 🔐 **Authentication** | JWT-based login system with clinician and admin roles |
| 🗄️ **Patient Registry** | SQLite database stores patients, sessions, and compare groups |
| 📥 **PDF Export** | Download a professionally formatted clinical PDF report |

---

## 🗂️ Project Structure

```
neurosim-lab/
├── main.py                        # FastAPI app entry point
├── requirements.txt               # Python dependencies
├── .env.example                   # Environment variable template
├── .gitignore
├── README.md
│
├── backend/
│   ├── agents/                    # AI + signal processing agents
│   │   ├── eeg_agent.py           # Core EEG signal analysis
│   │   ├── explain_agent.py       # Clinical report generator
│   │   ├── chat_agent.py          # Conversational AI agent
│   │   ├── comparator_agent.py    # Longitudinal history comparator
│   │   ├── sleep_agent.py         # Sleep stage classifier
│   │   ├── KnowledgeAgent.py      # RAG knowledge retrieval
│   │   ├── PatientMetadataAgent.py # EDF header extractor
│   │   ├── pdf_report.py          # PDF report generator
│   │   └── waveform_viewer.py     # Waveform viewer (Streamlit)
│   │
│   ├── api/                       # FastAPI routers
│   │   ├── auth_router.py         # Login, register, JWT
│   │   ├── patients_router.py     # Patient CRUD
│   │   └── analysis_router.py     # EEG analysis, chat, compare
│   │
│   ├── core/                      # Shared utilities
│   │   ├── auth.py                # JWT + bcrypt helpers
│   │   └── serializer.py          # Numpy → JSON serializer
│   │
│   └── db/                        # Database layer
│       ├── models.py              # SQLAlchemy models
│       └── database.py            # CRUD helpers + session factory
│
├── frontend/
│   ├── index.html                 # Login page
│   └── app.html                   # Main application
│
├── docs/
│   └── api.md                     # API documentation
│
├── scripts/
│   └── create_admin.py            # CLI to create admin user
│
└── tests/
    └── test_analysis.py           # Basic unit tests
```

---

## 🚀 Quick Start

### 1. Clone and setup

```bash
git clone https://github.com/your-username/neurosim-lab.git
cd neurosim-lab
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
```

Edit `.env` and add your Groq API key:
```
GROQ_API_KEY=gsk_your_key_here
SECRET_KEY=your-random-secret-key
```

Get a free Groq API key at **[console.groq.com](https://console.groq.com)**

### 3. Run the server

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### 4. Open in browser

```
http://localhost:8000
```

Register an account and start uploading `.edf` files.

---

## 🔑 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/auth/register` | Create new account |
| `POST` | `/api/auth/login` | Login → JWT token |
| `GET`  | `/api/auth/me` | Current user info |
| `GET`  | `/api/patients/` | List patients |
| `POST` | `/api/patients/` | Create patient |
| `GET`  | `/api/patients/{id}` | Patient detail + sessions |
| `DELETE` | `/api/patients/{id}` | Delete patient |
| `POST` | `/api/analyze` | Upload EDF → full analysis |
| `POST` | `/api/chat` | Chat about current report |
| `POST` | `/api/compare` | Compare multiple sessions |
| `POST` | `/api/smart-suggestions` | Contextual questions |
| `GET`  | `/api/report/pdf` | Download PDF |
| `GET`  | `/api/health` | Health check |

Full API docs available at `http://localhost:8000/docs` (Swagger UI).

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|------------|
| **Backend** | FastAPI, Python 3.11 |
| **AI / LLM** | Groq API, LLaMA-3.3-70b-versatile |
| **LLM Framework** | LangChain |
| **EEG Processing** | MNE-Python, SciPy, NumPy |
| **Sleep Staging** | YASA |
| **Vector Store** | ChromaDB + sentence-transformers |
| **Database** | SQLite via SQLAlchemy |
| **Auth** | JWT (python-jose) + bcrypt (passlib) |
| **PDF** | ReportLab |
| **Frontend** | Vanilla HTML/CSS/JS |
| **Voice Input** | Web Speech API (browser built-in) |

---

## ⚠️ Important Notes

- This platform is intended for **clinical research use only**
- AI-generated reports are **decision support tools** — not a replacement for expert neurologist review
- Patient EDF files contain sensitive medical data — secure your deployment appropriately
- Never commit your `.env` file or API keys to version control

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
