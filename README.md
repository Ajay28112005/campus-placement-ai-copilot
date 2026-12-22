# 🎓 Campus Placement AI Copilot (Tamil + English)

A placement-notice assistant for college students and placement cells.
Upload placement circulars (PDF or text, Tamil and/or English), ask
questions and get answers **with citations** (document name + page
number), check whether you are eligible for a drive, track application
deadlines, and generate mock interview questions from a job description.

> **Honest v1 note:** retrieval is hybrid TF-IDF + keyword search with
> extractive answers — no LLM and no API key needed to run. This is
> deliberate: the system only answers from uploaded documents and says
> "not found" instead of hallucinating. The retrieval layer is isolated
> behind a small interface so embeddings + Qdrant/pgvector and an LLM
> answer-rewrite step can replace it later (see Roadmap).

## Problem

Students miss placement drives because notices are scattered across
circulars, PDFs and notice boards, eligibility rules (batch, CGPA,
backlogs) are buried in text, and deadlines are easy to forget. This
project turns those notices into a searchable, cited, deadline-aware
assistant.

## Features

- 📄 **Upload notices** — PDF, `.txt` or `.md`; text is chunked per page
  and stored in SQLite.
- 💬 **Cited Q&A** — hybrid TF-IDF/keyword retrieval over Tamil + English
  text; every answer carries document + page citations; unanswerable
  questions return an explicit "not found".
- ✅ **Eligibility checker** — batch / CGPA / backlog rules are extracted
  from the notice itself, quoted back, and compared with the student's
  profile with a reason for every rule.
- ⏰ **Deadline tracker** — "apply by / last date / கடைசி தேதி" dates are
  extracted (English and Tamil month names, multiple date formats) and
  listed with days left.
- 🎤 **Mock interview generator** — paste a JD; skills are detected and
  targeted interview questions are returned.
- 🖥️ **Web UI** — single-page frontend served by FastAPI; sample notices
  are pre-loaded so anyone can try it in seconds.
- 🧪 **Evaluation harness** — 24-question sample eval set with measured
  answer-found and citation-accuracy rates.
- 🐳 **Docker** — `docker compose up` runs the whole app.

## Screenshots

_Add screenshots here after running locally: home page, a cited answer,
the eligibility result, and the deadlines table. (Placeholder — capture
from http://127.0.0.1:8000 and save under `docs/`.)_

## Architecture

```
Browser (single-page HTML/JS)
        │  REST/JSON
FastAPI app (app/main.py)
        ├── app/copilot.py   retrieval, eligibility rules, deadline
        │                    extraction, mock interview questions
        └── app/db.py        SQLite: documents, chunks, deadlines
sample_data/                 3 clearly-labelled sample notices
evaluation/                  eval set + runner + results.json
tests/                       pytest unit + API tests
```

Data flow: upload → extract text per page → chunk → store in SQLite →
rebuild TF-IDF index → questions retrieve top chunks → answer sentences
are selected from the best chunk only (so one company's rules never mix
into another company's answer) → citations returned with the answer.

## Run it (2 minutes)

```bash
git clone <your-repo-url>
cd campus-placement-ai-copilot
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000 for the UI, or http://127.0.0.1:8000/docs
for the interactive API explorer. Three sample notices are loaded
automatically on first run (set `SEED_SAMPLES=0` for an empty start).

Docker alternative:

```bash
docker compose up --build
```

## API endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Status, document and chunk counts |
| GET | `/api/documents` | List uploaded documents |
| POST | `/api/upload` | Upload a PDF/text notice (multipart `file`) |
| DELETE | `/api/documents/{id}` | Delete a document and its data |
| POST | `/api/ask` | `{"question": "..."}` → cited answer |
| POST | `/api/eligibility` | `{"batch":2027,"cgpa":7.5,"backlogs":0,"document_id":1}` |
| GET | `/api/deadlines?upcoming=true` | Extracted deadlines with days left |
| POST | `/api/mock-interview` | `{"jd_text": "..."}` → detected skills + questions |

Example:

```bash
curl -X POST http://127.0.0.1:8000/api/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "What is the minimum CGPA for ExampleTech?"}'
```

## Tests and evaluation (measured)

```bash
pip install -r requirements-dev.txt
python -m pytest -q            # 14 passed
python -m evaluation.run_eval  # writes evaluation/results.json
```

Measured on the bundled sample notices and the 24-question eval set
(22 answerable + 2 deliberately unanswerable), 22 Dec 2026:

| Metric | Result |
|---|---|
| Answer-found rate (expected keywords in answer) | 22/22 = 100% |
| Citation accuracy (top citation = expected document) | 22/22 = 100% |
| Not-found accuracy (unanswerable → "not found") | 2/2 = 100% |
| Overall pass rate | 24/24 = 100% |
| Automated tests | 14 passed |

Small-sample honesty: 24 questions over 3 sample notices is a smoke
test, not a benchmark. The next step is a 50–100 question set over real
college circulars, including scanned PDFs and Tanglish questions.

## Limitations (v1)

- TF-IDF retrieval matches words, not meaning; paraphrased questions can
  miss. Embeddings are the planned fix.
- Answers are extractive sentences, not LLM-written summaries.
- Scanned/image PDFs need OCR first (not included yet).
- Eligibility and deadline extraction are rule-based; unusual notice
  formats may need new patterns. Extracted rules are always quoted so a
  human can verify.
- Single-user local app: no login/auth yet. Do not expose it publicly
  with private documents.

## Roadmap

1. Embeddings + Qdrant/pgvector retrieval behind the same `ask()` API.
2. Optional LLM answer rewrite using only retrieved chunks, citations kept.
3. OCR for scanned circulars; Tanglish question support.
4. Deadline reminders (email/calendar) with human approval — never auto-apply.
5. Bigger eval set (50–100 real questions) + latency logging.
6. Deploy publicly (Render/Hugging Face Spaces) with auth.

## Interview talking points

- "Verum chatbot illa — citations, eligibility rules, evaluation,
  deployment ellame irukku. Document-la illadha answer-a system solladhu."
  (Not just a chatbot: citations, eligibility rules, evaluation and
  deployment are built in, and the system refuses to answer beyond the
  documents.)
- Why extractive answers first: zero hallucination risk, no API cost,
  and the eval harness proves quality before adding an LLM.
- The not-found guardrail: if under half the question's content words
  appear in the best chunk, return "not found".
- Tamil handling: Unicode tokenisation (U+0B80–U+0BFF) and Tamil month
  names in deadline extraction.
- Trade-offs: SQLite vs PostgreSQL, TF-IDF vs embeddings, and how the
  code is structured for each upgrade.

## Resume bullets

- Built a Tamil/English placement-notice assistant (FastAPI, SQLite)
  with cited extractive Q&A, eligibility-rule extraction and deadline
  tracking; 24-question evaluation harness measuring answer-found and
  citation accuracy.
- Implemented hybrid TF-IDF/keyword retrieval with an anti-hallucination
  not-found guardrail; Dockerised the app and added CI tests
  (14 pytest tests) via GitHub Actions.

## Push this to GitHub

1. Create an empty repository on GitHub named
   `campus-placement-ai-copilot` (no README/.gitignore — this project
   already has them).
2. From this folder, run:

```bash
git init
git add .
git commit -m "Campus Placement AI Copilot v1: cited Q&A, eligibility, deadlines"
git branch -M main
git remote add origin https://github.com/<your-username>/campus-placement-ai-copilot.git
git push -u origin main
```

3. Add screenshots and a short demo video link to this README, and pin
   the repo on your GitHub profile.

## Licence

MIT — see [LICENSE](LICENSE).
