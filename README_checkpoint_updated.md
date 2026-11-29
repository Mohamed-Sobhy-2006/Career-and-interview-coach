# 🚀 Career & Interview Coach
### 🤖 Persona-aware career coaching, resume analysis, job matching & RAG

<p align="center">
  An accessible career assistant that adapts to a user's needs while supporting resume analysis, interview practice, job matching, and career guidance.
</p>

## ✅ Week 8–9 Checkpoint (29 November 2026)

- **Run status:** The application can be started locally by following the Installation & Setup instructions below. The backend runs with FastAPI, and the frontend is served separately.
- **API credentials:** The default LLM provider is Groq. Add `GROQ_API_KEY` to the `.env` file in the project root. `HF_TOKEN` is used for the Hugging Face fallback; Gemini is optional when `LLM_PROVIDER=gemini`.

### Principle Feature — Persona-Aware Career Coach

The running application includes automatic coaching modes: it detects the user's current coaching needs and adapts the response style and task routing accordingly.

**Live evidence:** Add one screenshot captured from the running application below.

![Persona-Aware Career Coach running in the application](screenshots/principle-feature.png)

> Before submitting the checkpoint, replace `screenshots/principle-feature.png` with the path to your actual screenshot and make sure the image is committed to the repository. Confirm the app runs from a fresh clone before describing the run status as successful.

---

---

## 📌 Overview

**AI Resume Analyzer** is an AI-powered career assistance platform designed to help candidates understand their professional profiles, evaluate their compatibility with job opportunities, and identify areas for career improvement.

The system combines **Large Language Models (LLMs)**, **Retrieval-Augmented Generation (RAG)**, semantic search, and structured data processing to deliver intelligent resume analysis and personalized career recommendations.

Users can upload their resumes, explore job opportunities, compare their skills against job requirements, and receive actionable recommendations through an integrated web application.

The platform consists of three main AI components:

- 📄 **Resume Analyzer Agent:** Extracts and analyzes structured candidate information from resumes.
- 🎯 **Job Matching Agent:** Evaluates candidate compatibility with job requirements.
- 🧭 **Career Advisor Agent:** Generates personalized career guidance using a RAG-powered knowledge base.

---

## ✨ Key Features

### 📄 1. AI-Powered Resume Analysis
- Upload resumes in PDF and DOCX formats.
- Automatically extract readable resume content.
- Generate structured candidate profiles.
- Identify programming languages separately from technical skills.
- Analyze education, experience, strengths, and weaknesses.
- Generate AI-powered resume summaries.

### 💼 2. Intelligent Job Analysis
- Analyze job titles and descriptions.
- Extract required and preferred skills.
- Identify experience and education requirements.
- Detect job seniority and relevant keywords.
- Store structured job information for future matching.

### 🎯 3. Resume–Job Matching
- Compare candidate skills with job requirements.
- Identify matched and missing required skills.
- Evaluate preferred skill compatibility.
- Calculate a job match score.
- Calculate the score deterministically in Python, weighting required skills more heavily than preferred skills; omit the score when a job has no listed skills.
- Normalize common aliases such as `sklearn`/`scikit-learn`, `torch`/`pytorch`, and `ML`/`machine learning`.
- Generate explanations for matching results.
- Provide 3–5 actionable improvement steps grounded in the computed missing skills.

### 🧠 4. RAG-Based Career Advisor
- Retrieve relevant information from a dedicated career knowledge base.
- Generate semantic embeddings using Sentence Transformers.
- Store and retrieve knowledge chunks through ChromaDB.
- Provide personalized learning recommendations.
- Suggest relevant certifications and learning resources.
- Generate career roadmaps and resume improvement advice.
- Compare resume skills directly with the selected target job and produce a structured, ordered learning plan from the computed gaps.
- Ground recommendations in retrieved knowledge instead of relying only on general LLM knowledge.

### ⚙️ 5. Backend & Data Management
- RESTful API built with FastAPI.
- User registration and login.
- Resume and job management.
- Persistent application data using SQLite.
- Configurable AI providers.
- Structured JSON responses for frontend integration.

### 🎭 6. Automatic coaching modes
- Combines Python writing/request features with a JSON-mode LLM classifier, then smooths persona scores per session with an exponential moving average and hysteresis.
- Uses signals from the recent conversation (brevity, sentence structure, specificity, technical detail, interview practice, rubric control, appeals, and reported results); names and demographic attributes are explicitly excluded.
- Shows the style reason and confidence, with a collapsed signal detail. A manual style override stays active until the user resets to automatic detection.
- Routes each message to a specific task (CV line, summary/review, interview, rubric, career advice, small talk, or clarification).
- Lets the user choose an active uploaded resume; coach replies show the file source and verified text evidence.
- Verifies summary/review quotations against extracted resume lines, including conservative fuzzy matching; unverified quotes are dropped and only one relevant notice is shown when no line can be verified.
- Builds the “Why this answer?” panel from structured source, evidence, scoring, reason, and limits fields so non-scored replies do not mention a rubric.
- Keeps the last eight chat messages and the resume choice per account/session in the browser for follow-ups.
- Produces a copyable, evidence-grounded rewrite for a supplied CV line and does not score a request when its text is missing.
- Starts with simple help when intent is unclear and asks one brief clarifying question.
- Supports one-question-at-a-time interview practice and an editable, weighted rubric with contestable feedback.
- Uses a centered, responsive chat column with a fixed composer, scrollable mobile suggestion row, accessible reply feedback, and an optional disclosure.

---

## 🏗️ System Architecture

The application follows a modular architecture that separates the frontend, backend API, AI services, database, and RAG knowledge base.

### 🔄 High-Level Architecture

```mermaid
flowchart TD
    A["👤 User"] --> B["Frontend<br/>HTML, CSS, JavaScript"]
    B --> C["FastAPI Backend"]

    C --> D["API Routes"]
    D --> E["AI Services Layer"]

    E --> F["Resume Analyzer Agent"]
    E --> G["Job Matching Agent"]
    E --> H["Career Advisor Agent"]

    F --> I["LLM Provider"]
    G --> I
    H --> J["RAG Pipeline"]

    J --> K["Knowledge Base"]
    J --> L["Sentence Transformers"]
    L --> M["ChromaDB"]
    M --> J

    I --> N["Groq / Hugging Face fallback / optional Gemini"]

    E --> O["SQLite Database"]
    E --> P["Resume File Storage"]

    N --> Q["Structured AI Results"]
    Q --> B
```

### 🔍 Main Workflow

1. The user interacts with the frontend.
2. The frontend sends HTTP requests to the FastAPI backend.
3. FastAPI validates requests and routes them to the appropriate service.
4. Uploaded resumes are stored and converted into readable text.
5. AI services analyze resumes and job descriptions.
6. The Job Matching Agent compares candidate skills with job requirements.
7. The Career Advisor retrieves relevant knowledge from ChromaDB.
8. The selected LLM generates structured results and personalized recommendations.
9. Application data is stored in SQLite and the results are returned to the frontend.

---

## 🤖 AI Agent Architecture

The platform organizes its core AI capabilities into three specialized agents.

| Agent | Responsibility |
|---|---|
| 📄 Resume Analyzer Agent | Extracts and analyzes structured candidate information from resumes. |
| 🎯 Job Matching Agent | Compares candidate skills against job requirements and calculates compatibility. |
| 🧭 Career Advisor Agent | Uses RAG to provide personalized career guidance and learning recommendations. |

Each agent focuses on a specific task while sharing the underlying AI service layer.

---

## 🧠 RAG Pipeline

The Career Advisor uses **Retrieval-Augmented Generation (RAG)** to generate knowledge-grounded career recommendations.

### How It Works

```mermaid
flowchart TD
    A["📚 Knowledge Base (.txt Files)"] --> B["Document Loading"]
    B --> C["Text Chunking"]
    C --> D["Sentence Transformer Embeddings"]
    D --> E["ChromaDB Vector Store"]

    F["💬 Candidate Career Query"] --> G["Query Embedding"]
    G --> H["Semantic Similarity Search"]
    E --> H

    H --> I["Top 5 Relevant Chunks"]
    I --> J["Combine Retrieved Context<br/>with Candidate Profile"]
    J --> K["LLM Career Advisor"]
    K --> L["🎯 Personalized Career Guidance"]
```

### Retrieval Process

1. Load text documents from the `knowledge_base/` directory.
2. Split documents using `RecursiveCharacterTextSplitter`.
3. Use a chunk size of 500 characters with an overlap of 50 characters.
4. Generate normalized embeddings using Sentence Transformers.
5. Store document chunks and metadata in a persistent ChromaDB collection named `career_knowledge`.
6. Convert candidate-specific queries into embeddings.
7. Retrieve the top 5 relevant knowledge chunks.
8. Combine the retrieved context with the candidate's resume profile and missing skills.
9. Send the context to the Career Advisor LLM.
10. Return structured career recommendations.

### 📚 Knowledge Base

The knowledge base contains resources covering:

- 🛣️ Career roadmaps.
- 🏅 Certifications.
- 📖 Learning resources.
- 📝 Resume guidelines.
- ✍️ Resume improvement strategies.
- 💻 Technical and professional skills.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| 💻 Programming Language | Python |
| ⚡ Backend Framework | FastAPI |
| 🎨 Frontend | HTML, CSS, JavaScript |
| 🗄️ Database | SQLite |
| 🔎 Vector Database | ChromaDB |
| 🧠 LLM Providers | Groq (default), Hugging Face fallback, optional Google Gemini |
| 🔢 Embeddings | Sentence Transformers |
| 📦 RAG & Text Processing | LangChain Text Splitters |
| 📄 PDF Processing | pypdf |
| 📝 DOCX Processing | python-docx |
| ✅ Data Validation | Pydantic |
| 🔐 Authentication Support | bcrypt |
| ⚙️ Environment Management | python-dotenv |
| 🌐 ASGI Server | Uvicorn |
| 🐳 Containerization | Docker, Docker Compose |

---

## 📂 Project Structure

```text
ai-resume-analyzer/
│
├── backend/
│   ├── uploads/
│   ├── coach.py
│   ├── database.py
│   ├── main.py
│   ├── models.py
│   ├── routes.py
│   ├── run_testset.py
│   └── services.py
│
├── frontend/
│   ├── coach.css
│   ├── coach.js
│   ├── index.html
│   ├── script.js
│   └── style.css
│
├── knowledge_base/
│   ├── career_roadmaps.txt
│   ├── certifications.txt
│   ├── learning_resources.txt
│   ├── resume_guidelines.txt
│   ├── resume_improvement.txt
│   └── skills.txt
│
├── chroma_db/
│   └── Persistent vector database files
│
├── Documents/
│   └── AI_Resume_Analyzer_Project_Documentation.docx
│
├── tests/
│   ├── testset_sample.csv
│   └── test_coach.py
│
├── .dockerignore
├── .env.example
├── .gitignore
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
├── test.py
└── README.md
```

### 📦 Backend Components

| File | Description |
|---|---|
| `main.py` | FastAPI application and API entry point. |
| `routes.py` | API route definitions. |
| `services.py` | Core AI services, LLM integration, resume analysis, job matching, and RAG functionality. |
| `database.py` | Database connection and persistence layer. |
| `models.py` | Request and data models. |
| `coach.py` | Career coaching functionality. |
| `run_testset.py` | Test-set execution support. |

---

## 🚀 Installation & Setup

### 📋 Prerequisites

- Python 3.11 or newer and Git.
- A Groq API key. Configure a Hugging Face token as the fallback.
- Docker and Docker Compose v2 for the container setup (optional).

The project lives in `week 6&7/Project files/`. Run these commands in Windows PowerShell from the repository root:

```powershell
Set-Location "week 6&7\Project files"
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Add your provider credentials to `.env`. Groq is the default (`llama-3.3-70b-versatile`), with Hugging Face as fallback. Gemini remains available by setting `LLM_PROVIDER=gemini`. Never commit `.env` or paste credentials into chat or logs. The local `BAAI/bge-base-en-v1.5` embedding model downloads on the first RAG request.

Start the backend from the project directory:

```powershell
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

In a second terminal, serve the frontend:

```powershell
Set-Location "week 6&7\Project files"
python -m http.server 5500 --directory frontend
```

Open `http://127.0.0.1:5500`. The API and interactive docs are at `http://127.0.0.1:8000` and `http://127.0.0.1:8000/docs`.

#### Docker Compose

Create `.env` from `.env.example` if it does not already exist, then run:

```powershell
Set-Location "week 6&7\Project files"
docker compose up --build
```

Open the frontend at `http://localhost:5500`; backend docs are at `http://localhost:8000/docs`. SQLite and Chroma data use persistent Docker volumes; local database files are not copied into or overwritten by the image.

---

## 🌐 API Endpoints

The backend exposes the following core API capabilities:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome endpoint. |
| POST | `/llm/test` | Send a short AI provider check for a registered account. |
| POST | `/register` | Register a new user. |
| POST | `/login` | Authenticate a user. |
| POST | `/resume/upload` | Upload and analyze a resume. |
| GET | `/resume/{resume_id}` | Retrieve a stored resume. |
| POST | `/jobs` | Create and analyze a job. |
| GET | `/jobs` | Retrieve available jobs. |
| GET | `/jobs/search` | Search jobs by title, location, or skill. |
| GET | `/jobs/{job_id}` | Retrieve a specific job. |
| PUT | `/jobs/{job_id}` | Update a job and rerun its analysis. |
| POST | `/jobs/{job_id}/match` | Match a resume against a job. |
| GET | `/coach/session/{session_id}` | Retrieve a session's detected mode and rubric settings. |
| POST | `/coach/chat` | Chat with the persona-adaptive career coach. |
| POST | `/coach/mode` | Override the detected coaching mode. |
| POST | `/coach/rubric` | Save advanced rubric weights (must total 100). |
| POST | `/coach/feedback` | Rate an AI reply. |
| POST | `/coach/challenge` | Contest unsupported or incorrect feedback. |

---

## 🧪 Testing

The repository includes test-related files and a sample test dataset:

```text
tests/
├── testset_sample.csv
└── test_coach.py
```

Run the offline, stubbed tests from the project directory:

```powershell
python -m pytest -q
python test.py
```

`backend/run_testset.py` is an optional live-server evaluation and calls the configured model.

#### Manual persona checklist

- **Resume context:** Upload two synthetic resumes with distinct projects. Select each in Career Coach, ask “Summarize my CV,” and verify the source filename and quote change. Select “None / paste text instead” and confirm the coach asks for text or upload.
- **Mariam:** Ask, “Please make one quick fix to this CV bullet: ‘Helped with reports.’” Confirm a simple, copyable rewrite, one next step, and a rating only for the supplied line. Then ask “Fix one line for me” without a line and confirm it asks for the missing text without a rating.
- **Daniel:** Ask, “Start a mock interview.” Answer the first question; confirm one answer at a time, one strength/tip, and an increasing progress count.
- **Aiko:** Ask, “Show the rubric weights and explain the scoring.” Open **More options**, change weights to total 100, submit feedback, then contest it and confirm a re-evaluation using the reason and edited weights.
- **Style stability:** Send a short CV-edit request, then an unrelated one-off mention of “weights”; confirm the detected style stays stable. Follow with an explicit request to edit rubric weights and contest feedback; confirm the style adapts. Use **Not me? Change mode** to select a mode, then **Reset to detected style** to resume detection.
- **Responsive layout:** Check the coach at 360px and desktop width. Confirm only the composer is fixed, the page has no horizontal scroll, the suggestion row can scroll on mobile, and the style detail is collapsed by default.
- **Provider check:** Sign in with the test account and select **Test AI connection** on Overview. The result names the provider that answered and indicates when a fallback was used; each check sends one short request.

---

## 🔑 Environment Variables

| Variable | Purpose |
|---|---|
| `LLM_PROVIDER` | `groq` by default; `huggingface` or optional `gemini` can be selected. |
| `GROQ_API_KEY` | Groq API key. |
| `GROQ_MODEL` | Defaults to `llama-3.3-70b-versatile`. |
| `HF_TOKEN` | Hugging Face fallback token. |
| `HF_MODEL` | Hugging Face chat model used for fallback. |
| `GEMINI_API_KEY` | Optional Gemini key when `LLM_PROVIDER=gemini`. |
| `GEMINI_MODEL` | Optional Gemini model. |
| `EMBEDDING_MODEL` | Local Sentence Transformer model for RAG. |
---

## 🌟 Key Design Highlights

- 🧩 **Modular Architecture:** Separates frontend, API routes, AI services, and persistence.
- 🤖 **Specialized AI Agents:** Divides resume analysis, job matching, and career advising into focused components.
- 🔄 **LLM Provider Flexibility:** Groq by default, Hugging Face fallback, and optional Gemini.
- 🧠 **Knowledge-Grounded Generation:** Uses RAG to ground career recommendations in project-specific resources.
- 📦 **Structured AI Outputs:** Uses structured JSON results for easier integration with the frontend.
- 🎯 **Skill Normalization:** Handles common variations in skill naming to improve matching consistency.
- 🛡️ **Consistent Matching:** Calculates scores from validated skill matches instead of trusting an LLM-supplied score.
- 💾 **Persistent Storage:** Uses SQLite for application records and ChromaDB for vector knowledge.

---

## 🔮 Future Improvements

Potential directions for future development include:

- Expand resume evaluation and feedback capabilities.
- Improve job recommendation and ranking mechanisms.
- Add more career knowledge sources.
- Enhance evaluation metrics for resume–job matching.
- Introduce additional LLM providers.
- Improve frontend user experience and reporting.
- Expand automated testing and system evaluation.

---

## 👥 Team Members

We are a team of developers collaborating to build an AI-powered career assistance platform.

| # | Team Member | GitHub Profile |
|---|---|---|
| 1 | Mohamed Sobhy Mohamed | [@Mohamed-Sobhy-2006](https://github.com/Mohamed-Sobhy-2006) |
| 2 | Mohamed Ayman Yahya | [@MohamedAymanDev](https://github.com/MohamedAymanDev) |
| 3 | Mohamed Amir Abozaid | [@Mohamed-Amir-Abozaid](https://github.com/Mohamed-Amir-Abozaid) |
| 4 | Ahmed Badwy Mohamed | [@A7medBadwy](https://github.com/A7medBadwy) |

---

## 🎓 Acknowledgment

Developed as part of the **ITI – AI Agents & Python Internship**, demonstrating practical experience in:

- Python backend development.
- AI agent design and implementation.
- Large Language Model integration.
- Prompt engineering and structured outputs.
- Embeddings and vector databases.
- Retrieval-Augmented Generation (RAG).
- FastAPI application development.
- Integration of AI services with databases and frontend applications.

---

<p align="center">
  <b>🚀 AI Resume Analyzer</b><br>
  Turning Resumes into Actionable Career Insights. 🎯
</p>
