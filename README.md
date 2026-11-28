# Mini ClassBuild

An AI-powered micro-course generator built with Python, Streamlit, Groq (`openai/gpt-oss-20b`), Pydantic v2, and local semantic search.

---

## 1. Overview

Mini ClassBuild turns a topic, difficulty level, and lesson count (2–5) into a validated course outline, expands individual lessons (optionally grounded in an uploaded PDF with verified page citations), creates locally graded five-question quizzes, provides a lesson-specific Q&A tutor, and saves or exports courses as JSON and Markdown.

## 2. Technology Stack

- **Python 3.11+**
- **Streamlit** — interactive web interface and `AppTest` UI testing
- **Groq SDK** — LLM API provider (default model: `openai/gpt-oss-20b`)
- **Pydantic v2** (`pydantic>=2,<3`) — strict schema and domain validation
- **pypdf** — in-memory PDF text extraction
- **sentence-transformers** (`all-MiniLM-L6-v2`) + **NumPy** — local CPU embeddings and cosine similarity search

## 3. System Requirements

- Python **3.11 or higher**
- A Groq API key for live AI generation (not required for offline tests or evaluation)
- Internet access for live Groq requests and first-time installation / embedding model download (~90 MB from Hugging Face)

## 4. Virtual Environment Setup

Create and activate a virtual environment from the project root:

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
If PowerShell blocks script execution:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 5. Installation

```bash
python -m pip install -r requirements.txt
```

## 6. Environment Configuration (`.env`)

Copy `.env.example` to `.env` and add your Groq API key:

```bash
# Windows PowerShell
copy .env.example .env

# macOS / Linux
cp .env.example .env
```

Variables documented in `.env.example`:
- `GROQ_API_KEY` *(required)* — your Groq API key (never commit `.env`)
- `GROQ_MODEL` *(optional, default `openai/gpt-oss-20b`)*
- `GROQ_TIMEOUT_SECONDS` *(optional, default `60`)*
- `GROQ_MAX_RETRIES` *(optional, default `1`, clamped to `0–3`)*
- `MINICLASSBUILD_SAVE_DIR` *(optional, default `saved_courses`)*

Verify your Groq connection before launching the app:
```bash
python -m scripts.test_groq_connection
```

## 7. Launching the Application

```bash
python -m streamlit run app.py
```

## 8. Generating Courses, Lessons & Quizzes

1. Enter a **Course Topic**, select **Difficulty** (`Beginner`, `Intermediate`, or `Advanced`), and pick **2–5 lessons**.
2. Click **Generate Course**. If a new request fails, your previous valid course remains displayed with a clear notice.
3. Expand any lesson and click **Generate Lesson Content**. Generated lessons are cached in session state.
4. Click **Generate Quiz** under a generated lesson, answer all 5 questions, and click **Submit Answers** for local Python grading. Use **Try Again** to retake the same quiz with cleared answers.

## 9. Reference PDF Upload, Search & Grounded Lessons

- Open **Reference PDF (Optional)** to upload a `.pdf` file (up to `10 MB`).
- The app extracts text per page in memory, splits it into overlapping `800`-character chunks (`150`-character overlap), and lets you run local semantic search.
- Enable **Use Uploaded PDF as Reference** before generating a lesson to ground sections in retrieved passages with validated page citations. If the PDF lacks relevant evidence, the app explains why and offers **Generate Without PDF**.

## 10. Lesson-Specific Q&A Tutor

- Every generated lesson includes a **Lesson Q&A Tutor** with its own isolated chat history.
- Toggle **Answer from the uploaded PDF** for citation-checked PDF answers, or leave it off for lesson-mode tutoring.
- Use **Clear Chat** to clear only the active lesson's conversation.

## 11. Saving, Loading & Exporting Courses

- Use the **Saved Courses** panel to **Save Course** or **Update Saved Course** to local JSON (`saved_courses/course-<id>.json`).
- **What is saved**: outline, generated lessons (with citations), quizzes, identifiers, timestamps, selected lesson, and PDF metadata (`filename` + SHA-256 `fingerprint`).
- **What is NOT saved**: API keys, chat history, submitted quiz answers, raw PDF files, or embedding vectors.
- **PDF re-upload behaviour**: Loading a saved PDF-based course keeps its saved lessons and citations visible, but new PDF-grounded generation and PDF Q&A stay disabled until you re-upload the exact original PDF (matching SHA-256 fingerprint). A different file with the same name will not unlock them.
- Click **Download Course as Markdown** to export the course outline, generated lessons, sources, quizzes, and a separate **Answer Key** at the end without calling Groq.

## 12. Automated Tests & Offline Evaluation

All automated checks run completely offline using fakes and `httpx.MockTransport` (no Groq API key required):

```bash
# Run all unit tests
python -m unittest discover -s tests -t . -v

# Run the 25-scenario offline evaluation (writes JSON reports to evaluation_results/)
python scripts/run_evaluation.py

# Run the offline end-to-end workflow test
python -m unittest tests.test_end_to_end -v

# Run the complete one-command verification checker
python scripts/final_check.py --verbose
```

## 13. Offline Verification vs. Live Smoke Test

Offline checks prove validation rules, retry budgets, storage safety, and internal hand-offs using prepared responses. They do **not** verify your live Groq API key, quota, network connectivity, or model availability. Always run a brief manual live smoke test in Streamlit with your real `.env` after offline checks pass.

## 14. Troubleshooting

- **Missing API key**: Ensure `.env` exists in the project root with a valid `GROQ_API_KEY`.
- **Scanned/image-only PDF**: OCR is not performed; upload a text-selectable PDF.
- **Damaged saved file**: The Saved Courses panel reports unreadable files individually without breaking the app.
- **Embedding model download**: The first live PDF search downloads `all-MiniLM-L6-v2` (~90 MB) once and caches it locally.

## 15. Known Limitations & Deeper Documentation

- Local JSON storage only (no database or multi-user authentication).
- No OCR for scanned image-only PDFs.
- AI-generated explanations are schema-validated and citation-checked, not independently fact-checked.
- For internal design details, see `docs/how_it_works.md` and `docs/validation_audit.md`.
