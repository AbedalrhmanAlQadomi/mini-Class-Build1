# How Mini ClassBuild Works

This document explains the internal architecture of **Mini ClassBuild** across Stages 1–3.

## Layered Architecture

Dependencies strictly point downwards so business logic and RAG retrieval remain testable without Streamlit or live API calls:

```text
app.py (Streamlit UI & session state)
  ├── classbuild/services/   (generators, grader, grounded lessons, tutor chat)
  ├── classbuild/rag/        (PDF extraction, chunking, local embeddings, search)
  ├── classbuild/persistence/ (validated JSON schema v1 & atomic local store)
  └── classbuild/export/     (pure-Python Markdown renderer)
        ↓
  classbuild/llm/            (Groq SDK wrapper, bounded retries, secret redaction)
  classbuild/models/         (Pydantic v2 schemas & validators)
```

## Prompts, Structured Output & Retry Budget

Two independent retry layers exist and are bounded so they cannot multiply endlessly:

1. **SDK HTTP retries (`GROQ_MAX_RETRIES`)**: Configured in `classbuild/config.py` (default `1`, clamped to `0–3`) and passed to `groq.Groq(max_retries=...)`. The SDK retries only temporary transport/HTTP failures (timeouts, connection errors, `408/409/429/5xx`) and never retries client errors (`400/401/403/404`).
2. **Structured JSON retry (`MAX_ATTEMPTS = 2`)**: Handled in `classbuild/services/structured_output.py`. Only `InvalidJSONError` (syntax error, schema validation failure from Groq, or token truncation) triggers a single retry using a shorter retry system prompt. Pydantic validation failures (`ContentValidationError`) and API errors fail immediately without retrying.
3. **Secret redaction**: `redact_secrets()` strips any substring matching `gsk_[A-Za-z0-9_-]+` from API error details and structured failure logs before they reach the UI or terminal.

## PDF Chunking & Local Semantic Retrieval

- **In-memory PDF processing (`classbuild/rag/pdf_processor.py`)**: Validates `.pdf` extension, `<= 10 MB` size, non-empty bytes, and `%PDF-` header. Extracts text per page with `pypdf`, normalizes Unicode (NFC), preserves paragraphs and code indentation, and computes a SHA-256 `fingerprint` of the file bytes.
- **Page-aware chunking (`classbuild/rag/chunker.py`)**: Splits each page independently into chunks of up to `800` characters with `150` characters of overlap, preferring paragraph and sentence boundaries. Chunk IDs encode page and position (e.g., `p1-c1`, `p2-c1`). Chunks never span pages.
- **Embeddings & Cosine Similarity (`embeddings.py`, `retriever.py`)**: Uses `sentence-transformers/all-MiniLM-L6-v2` on CPU (`384` dimensions) loaded once per process via `@lru_cache`. `search_state.py` caches the `DocumentIndex` per `(document_fingerprint, model_name, chunk_ids)` so each PDF is embedded only once.

## Citations & Grounding Safeguards

- **Evidence gate**: Only passages scoring `>= 0.30` cosine similarity qualify as evidence. If none qualify, generation or PDF chat stops before calling Groq.
- **Pinned strict schemas**: Allowed passage IDs are injected as JSON Schema `enum` values so Groq cannot invent arbitrary IDs.
- **Untrusted PDF text**: Passages are wrapped in `<passage id="..." file="..." page="...">` tags with internal `<passage` tags neutralized, and displayed in Streamlit with `st.text` / `st.code` (never raw Markdown/HTML).
- **Source verification**: `LessonContent.check_citations()` verifies every cited ID matches the exact retrieved `SourceReference` (page number, filename, text, similarity) and `document_fingerprint`. `uncited_page_mentions()` rejects any grounded lesson that mentions a page number (`page 3`, `p. 3`, `pp. 3`) absent from its cited pages.

## Lesson-Specific Chat History

Each conversation is stored under a `ChatThreadKey(course_id, lesson_number, lesson_fingerprint, document_fingerprint)`:
- Switching courses, lessons, regenerating a lesson, or switching between Lesson Mode and PDF Mode automatically isolates threads.
- Every request includes the full current lesson in the system prompt plus at most the last `6` Q&A exchanges (`MAX_HISTORY_TURNS = 6`).
- Only complete `(question, answer)` pairs are appended, so a failed request never leaves an orphaned question.

## Saved-Course JSON Format & PDF Re-Upload Guard

- Saved files live in `saved_courses/course-<32-hex-id>.json` (configurable via `MINICLASSBUILD_SAVE_DIR`).
- **What is saved**: `schema_version` (`1`), `app`, `course_id`, `created_at`, `updated_at`, `topic`, `difficulty`, `outline`, `lessons`, `quizzes`, `source_document` (`filename` + `fingerprint` only), and `selected_lesson`.
- **What is never saved**: API keys, chat history, submitted quiz answers, raw PDF bytes, or embedding vectors.
- **Atomic writes**: `CourseStore.save()` validates with Pydantic, enforces the `2 MB` limit, writes to a temporary file in the same directory, calls `fsync`, and atomically swaps via `os.replace()`.
- **PDF re-upload behaviour**: Loading a saved PDF-based course preserves its saved lessons and citations as history, but locks new PDF-grounded generation and PDF Q&A until the user re-uploads a PDF with the exact matching SHA-256 fingerprint (a different file with the same name will not unlock them).
