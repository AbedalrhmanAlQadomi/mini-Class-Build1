# Validation and Reliability Audit (Step 10)

This audit traces every validation and reliability rule in **Mini ClassBuild** to the exact model, validator, service, or UI guard that enforces it, and records the two validation gaps and reliability hardening fixes closed in Step 10.

## 1. Course Configuration & Outline Rules

| Rule | Enforced By | Status |
| :--- | :--- | :--- |
| Non-empty topic (whitespace trimmed) | `classbuild.course_config.validate_course_config()` | Already enforced (Stage 1) |
| Difficulty strictly in `Beginner`, `Intermediate`, `Advanced` | `validate_course_config()` & `CourseOutline.difficulty` | Already enforced (Stage 1) |
| Lesson count real integer in `2..5` (rejects booleans/floats) | `validate_course_config()` | Already enforced (Stage 1) |
| Required course & lesson fields, no extra fields (`extra="forbid"`) | `CourseOutline`, `LessonOutline` (`classbuild/models/course.py`) | Already enforced (Stage 1) |
| Exact lesson count & matching difficulty vs. request | `CourseOutline.check_matches_request()` via `validate_outline()` | Already enforced (Stage 1) |
| Sequential lesson numbers `1..N` with no gaps or repeats | `CourseOutline.check_lesson_numbers()` | Already enforced (Stage 1) |
| Course objectives `3..5`, lesson objectives `2..3` | `CourseOutline.learning_objectives`, `LessonOutline.learning_objectives` | Already enforced (Stage 1) |
| **Unique lesson titles ignoring case and spacing** | `CourseOutline.check_unique_lesson_titles()` | **Fixed in Step 10** |

## 2. Lesson & Quiz Rules

| Rule | Enforced By | Status |
| :--- | :--- | :--- |
| Lesson has introduction, `2..4` sections, summary, exactly `2` exercises | `LessonContent` (`classbuild/models/lesson.py`) | Already enforced (Stage 1) |
| Lesson matches selected number & title (case/space insensitive) | `LessonContent.check_matches_selected_lesson()` | Already enforced (Stage 1) |
| Ordinary lessons never emit `grounding` or `source_ids` | `LessonContent.check_citations()` & `lesson_generator._without_source_fields()` | Already enforced (Stage 2) |
| Quiz has exactly `5` distinct questions, `4` distinct options, strict `0..3` answer | `Question.options_must_be_distinct()`, `Quiz.questions_must_be_distinct()` | Already enforced (Stage 1) |
| Quiz prerequisites checked before calling Groq | `QuizGenerator.generate_quiz()` | Already enforced (Stage 1) |
| Local Python grading rejects missing or invalid answer indices | `classbuild.services.quiz_grader.grade_quiz()` | Already enforced (Stage 1) |

## 3. PDF Ingestion, Grounded Lessons & Q&A Chatbot

| Rule | Enforced By | Status |
| :--- | :--- | :--- |
| `.pdf` extension, non-empty, `<= 10 MB`, `%PDF-` header, extractable text | `classbuild.rag.pdf_processor.validate_pdf_upload()` & `process_pdf()` | Already enforced (Stage 2) |
| Page-bounded overlapping chunks (`800` chars / `150` overlap), unique IDs | `classbuild.rag.chunker.chunk_pages()` & `ProcessedDocument.check_consistency()` | Already enforced (Stage 2) |
| Embedding matrix shape (`384`), finiteness, non-zero norms | `classbuild.rag.embeddings.validate_embedding_matrix()` | Already enforced (Stage 2) |
| Index matches current document fingerprint & chunk IDs | `classbuild.rag.retriever.check_index()` | Already enforced (Stage 2) |
| Grounded lesson evidence threshold (`>= 0.30`), max 1 citation regeneration | `GroundedLessonGenerator.generate_lesson()` | Already enforced (Stage 2) |
| Grounded citations match retrieved `allowed_sources` & `expected_fingerprint` | `LessonContent.check_citations()` | Already enforced (Stage 2) |
| **Grounded lesson cannot mention a page number absent from its citations** | `grounded_lesson_generator.uncited_page_mentions()` | **Fixed in Step 10** |
| PDF chat refuses unsupported questions without calling Groq | `LessonChatService._answer_from_pdf()` | Already enforced (Stage 2) |
| PDF chat citations & page mentions match retrieved sources | `ChatMessage.check_sources()` & `LessonChatService._answer_from_pdf()` | Already enforced (Stage 2) |

## 4. Reliability, Retry Budget, Secrets & State Preservation

| Rule | Enforced By | Status |
| :--- | :--- | :--- |
| Bounded SDK retries via `GROQ_MAX_RETRIES` (default `1`, clamped `0..3`) | `classbuild.config.get_settings()` & `GroqClient.__init__()` | **Fixed in Step 10** |
| Temporary HTTP failures retry within SDK budget; `400/401/403/404` never retry | `GroqClient` + verified with `httpx.MockTransport` in `tests/test_reliability.py` | **Fixed in Step 10** |
| Separate single JSON retry (`MAX_ATTEMPTS = 2`) only on `InvalidJSONError` | `classbuild.services.structured_output.request_structured_json()` | Already enforced (Stage 1) |
| Groq API keys (`gsk_...`) redacted from displayed errors and logs | `classbuild.llm.groq_client.redact_secrets()` & `_error_detail()` | **Fixed in Step 10** |
| Failed new course request preserves previous valid course with clear notice | `app.py` (`render_form()`, `keep_previous_course_notice()`) | **Fixed in Step 10** |

## 5. Persistence & Markdown Export (Step 11)

| Rule | Enforced By | Status |
| :--- | :--- | :--- |
| Saved course internal consistency (outline, lessons, quizzes, source_document, selected_lesson) | `SavedCourse.check_consistency()` (`classbuild/persistence/saved_course.py`) | Added in Step 11 |
| Safe 32-hex IDs, path containment, `2 MB` size limit, schema version `1`, atomic `os.replace()` | `CourseStore` (`classbuild/persistence/course_store.py`) | Added in Step 11 |
| Never persists API keys, chats, quiz answers, raw PDFs, or embeddings | `SavedCourse` (`extra="forbid"`) | Added in Step 11 |
| Loaded PDF-based course locks new PDF features until exact fingerprint PDF is re-uploaded | `app.py` (`required_source_document()`, `pdf_features_allowed()`) | Added in Step 11 |
| Offline Markdown export preserves order, marks ungenerated lessons, separates Answer Key | `classbuild/export/markdown_export.py` | Added in Step 11 |
