"""Mini ClassBuild — Streamlit entry point (Stages 1–3, Steps 1–12)."""

from __future__ import annotations

import logging
import re
import uuid
from datetime import datetime
from typing import Any

import streamlit as st
from pydantic import ValidationError

from classbuild.course_config import (
    DEFAULT_DIFFICULTY,
    DEFAULT_LESSONS,
    DIFFICULTY_LEVELS,
    MAX_LESSONS,
    MIN_LESSONS,
    CourseConfigError,
    validate_course_config,
)
from classbuild.export import course_filename, course_to_markdown
from classbuild.llm import GroqClientError, redact_secrets
from classbuild.models import ChatMessage, CourseOutline, LessonContent, Quiz
from classbuild.persistence import (
    CorruptedCourseFileError,
    CourseFileTooLargeError,
    CourseNotFoundError,
    CourseStorageError,
    CourseStore,
    InvalidCourseIdError,
    SavedCourse,
    SourceDocument,
    UnsupportedSchemaVersionError,
    build_saved_course,
    new_course_id,
)
from classbuild.rag import (
    COURSE_MATERIAL_KEY,
    DOC_KEY,
    EmbeddingError,
    EmbeddingService,
    ProcessedDocument,
    RetrievalError,
    attach_material_to_course,
    current_results,
    get_or_build_index,
    material_for_course,
    run_search,
    sync_learning_material,
)
from classbuild.services import (
    ChatAnswerError,
    ChatInputError,
    CourseGenerationError,
    CourseGenerator,
    GroundedLessonGenerator,
    InsufficientEvidenceError,
    LessonChatContext,
    LessonChatService,
    LessonGenerator,
    QuizGenerator,
    QuizResult,
    QuizSubmissionError,
    append_exchange,
    clear_thread,
    get_history,
    grade_quiz,
    prune_chats,
    readable_citations,
    remove_stale_grounded_lessons,
    thread_key,
    valid_thread_keys,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Session-state keys
CONFIG_KEY = "course_config"
OUTLINE_KEY = "course_outline"
LESSONS_KEY = "lesson_contents"
COURSE_ID_KEY = "course_id"
QUIZZES_KEY = "quizzes"
RESULTS_KEY = "quiz_results"
ATTEMPTS_KEY = "quiz_attempts"
EVIDENCE_NOTICES_KEY = "evidence_notices"
CHATS_KEY = "lesson_chats"
UPLOADER_KEY = "pdf_uploader"

SAVED_ID_KEY = "saved_course_id"
SAVED_CREATED_KEY = "saved_course_created_at"
SAVED_AT_KEY = "saved_course_updated_at"
SAVED_HASH_KEY = "saved_course_hash"
SOURCE_DOC_KEY = "saved_source_document"
SELECTED_LESSON_KEY = "selected_lesson_number"
SAVE_FLASH_KEY = "save_flash_message"

COURSE_STATE_KEYS = (
    CONFIG_KEY,
    OUTLINE_KEY,
    LESSONS_KEY,
    COURSE_ID_KEY,
    QUIZZES_KEY,
    RESULTS_KEY,
    ATTEMPTS_KEY,
    COURSE_MATERIAL_KEY,
    EVIDENCE_NOTICES_KEY,
    CHATS_KEY,
    SAVED_ID_KEY,
    SAVED_CREATED_KEY,
    SAVED_AT_KEY,
    SAVED_HASH_KEY,
    SOURCE_DOC_KEY,
    SELECTED_LESSON_KEY,
)

_MD_ESCAPE = re.compile(r"([\\`*_{}\[\]()#+\-.!|>])")


def plain(text: str) -> str:
    """Escape Markdown special characters so untrusted file names render as plain text."""
    return _MD_ESCAPE.sub(r"\\\1", str(text))


def _state_dict(key: str) -> dict[Any, Any]:
    if key not in st.session_state or not isinstance(st.session_state[key], dict):
        st.session_state[key] = {}
    return st.session_state[key]


def get_lesson_cache() -> dict[int, LessonContent]:
    """Return the lesson_contents dictionary from session state."""
    return _state_dict(LESSONS_KEY)


def current_pdf_fingerprint() -> str | None:
    """Return the SHA-256 fingerprint of the currently loaded PDF, or None."""
    doc = st.session_state.get(DOC_KEY)
    return doc.fingerprint if isinstance(doc, ProcessedDocument) else None


def required_source_document() -> SourceDocument | None:
    """Return the SourceDocument required by a loaded PDF-based course, if any."""
    src = st.session_state.get(SOURCE_DOC_KEY)
    return src if isinstance(src, SourceDocument) else None


def pdf_features_allowed() -> bool:
    """Return True if PDF-based generation and PDF Q&A are allowed for the current course."""
    doc = st.session_state.get(DOC_KEY)
    if not isinstance(doc, ProcessedDocument):
        return False
    required = required_source_document()
    if required is not None:
        return doc.fingerprint == required.fingerprint
    return True


def keep_previous_course_notice() -> None:
    """Display a clear notice when a failed new request leaves the previous course intact."""
    if st.session_state.get(OUTLINE_KEY) is not None:
        st.info(
            "Your previous valid course is still shown below because the new request did not succeed."
        )


def clear_course_state() -> None:
    """Clear all session-state keys belonging to the current course."""
    for key in COURSE_STATE_KEYS:
        st.session_state.pop(key, None)


def quiz_widget_prefix(lesson_number: int) -> str:
    """Build a unique widget-key prefix for a course, lesson, and quiz attempt."""
    course_id = st.session_state.get(COURSE_ID_KEY, "default")
    attempts = _state_dict(ATTEMPTS_KEY)
    attempt = attempts.get(lesson_number, 0)
    return f"quiz_{course_id}_l{lesson_number}_a{attempt}"


def retake_quiz(lesson_number: int) -> None:
    """Reset the stored quiz result and increment the attempt counter for a fresh form."""
    results = _state_dict(RESULTS_KEY)
    results.pop(lesson_number, None)
    attempts = _state_dict(ATTEMPTS_KEY)
    attempts[lesson_number] = attempts.get(lesson_number, 0) + 1


def current_evidence_notice(lesson_number: int) -> str | None:
    """Return a lesson's insufficient-evidence notice only if it matches the loaded PDF."""
    notices = _state_dict(EVIDENCE_NOTICES_KEY)
    entry = notices.get(lesson_number)
    if not isinstance(entry, dict):
        return None
    fp = current_pdf_fingerprint()
    if fp is None or entry.get("fingerprint") != fp:
        return None
    return entry.get("message")


def drop_stale_grounded_lessons() -> None:
    """Remove grounded lessons whose PDF is no longer loaded (skipped for loaded saved courses)."""
    if required_source_document() is not None or st.session_state.get(SAVED_ID_KEY):
        # Loaded courses preserve their saved grounded lessons as history.
        return
    lessons = get_lesson_cache()
    removed = remove_stale_grounded_lessons(
        lessons,
        current_pdf_fingerprint(),
        _state_dict(QUIZZES_KEY),
        _state_dict(RESULTS_KEY),
        _state_dict(ATTEMPTS_KEY),
    )
    if removed:
        nums = ", ".join(str(n) for n in removed)
        st.warning(
            f"Removed PDF-grounded lesson(s) {nums} because their reference PDF is no longer loaded."
        )


def prune_stale_chats() -> None:
    """Remove chat threads that no longer match the current course, lessons, or active PDF."""
    course_id = st.session_state.get(COURSE_ID_KEY)
    if not course_id:
        return
    chats = _state_dict(CHATS_KEY)
    active_fp = current_pdf_fingerprint() if pdf_features_allowed() else None
    valid = valid_thread_keys(course_id, get_lesson_cache(), active_fp)
    prune_chats(chats, valid)


def current_saved_course(course_id: str) -> SavedCourse:
    """Build a validated SavedCourse object from the current Streamlit session state."""
    outline: CourseOutline = st.session_state[OUTLINE_KEY]
    cfg = st.session_state.get(CONFIG_KEY) or {}
    topic = cfg.get("topic") or outline.title
    created_at = st.session_state.get(SAVED_CREATED_KEY)
    if isinstance(created_at, str):
        created_at = datetime.fromisoformat(created_at)
    selected_lesson = st.session_state.get(SELECTED_LESSON_KEY)
    if selected_lesson is not None and all(
        item.lesson_number != selected_lesson for item in outline.lessons
    ):
        selected_lesson = None

    course = build_saved_course(
        course_id=course_id,
        topic=topic,
        outline=outline,
        lessons=get_lesson_cache(),
        quizzes=_state_dict(QUIZZES_KEY),
        created_at=created_at,
        selected_lesson=selected_lesson,
    )
    return course


def save_current_course(store: CourseStore) -> bool:
    """Save or update the current course in store; leaves state unchanged on any error."""
    if st.session_state.get(OUTLINE_KEY) is None:
        st.warning("Generate a course outline before saving.")
        return False

    existing_id = st.session_state.get(SAVED_ID_KEY)
    target_id = existing_id or new_course_id()
    try:
        course = current_saved_course(target_id)
        store.save(course)
    except CourseFileTooLargeError as exc:
        st.error(f"Could not save course: {exc}")
        return False
    except InvalidCourseIdError as exc:
        st.error(f"Could not save course due to an invalid ID: {exc}")
        return False
    except CorruptedCourseFileError as exc:
        st.error(f"Could not save course because its data failed validation: {exc}")
        return False
    except CourseStorageError as exc:
        st.error(f"Storage error while saving course: {exc}")
        return False
    except ValidationError as exc:
        st.error(f"Course data could not be validated for saving: {exc}")
        return False
    except Exception:
        logger.exception("Unexpected error while saving course")
        st.error("An unexpected error occurred while saving the course.")
        return False

    st.session_state[SAVED_ID_KEY] = course.course_id
    st.session_state[SAVED_CREATED_KEY] = course.created_at
    st.session_state[SAVED_AT_KEY] = course.updated_at
    st.session_state[SAVED_HASH_KEY] = course.content_hash()
    st.session_state[SOURCE_DOC_KEY] = course.source_document
    action = "Updated" if existing_id else "Saved"
    st.session_state[SAVE_FLASH_KEY] = (
        f"{action} course **{plain(course.outline.title)}** successfully."
    )
    return True


def restore_saved_course(course: SavedCourse) -> None:
    """Replace the active course with a loaded SavedCourse without calling Groq."""
    clear_course_state()
    st.session_state[COURSE_ID_KEY] = uuid.uuid4().hex[:8]
    st.session_state[CONFIG_KEY] = {
        "topic": course.topic,
        "difficulty": course.difficulty,
        "lesson_count": len(course.outline.lessons),
    }
    st.session_state[OUTLINE_KEY] = course.outline
    st.session_state[LESSONS_KEY] = course.lessons_by_number()
    st.session_state[QUIZZES_KEY] = course.quizzes_by_number()
    st.session_state[RESULTS_KEY] = {}
    st.session_state[ATTEMPTS_KEY] = {}
    st.session_state[CHATS_KEY] = {}
    st.session_state[EVIDENCE_NOTICES_KEY] = {}
    st.session_state[SAVED_ID_KEY] = course.course_id
    st.session_state[SAVED_CREATED_KEY] = course.created_at
    st.session_state[SAVED_AT_KEY] = course.updated_at
    st.session_state[SAVED_HASH_KEY] = course.content_hash()
    st.session_state[SOURCE_DOC_KEY] = course.source_document
    st.session_state[SELECTED_LESSON_KEY] = course.selected_lesson
    if course.source_document is not None:
        st.session_state[COURSE_MATERIAL_KEY] = course.source_document.fingerprint


def render_header() -> None:
    """Render the application title and description."""
    st.title("Mini ClassBuild")
    st.caption("AI Course Generator · PDF-Grounded Lessons · Interactive Q&A · Local Save & Export")
    st.write(
        "Generate structured course outlines, expand individual lessons (optionally grounded in an "
        "uploaded PDF with verified page citations), take locally graded five-question quizzes, "
        "chat with a lesson tutor, and save or export your courses as JSON and Markdown."
    )


def render_sidebar() -> None:
    """Render the sidebar overview."""
    with st.sidebar:
        st.header("About Mini ClassBuild")
        st.write(
            "Build reliable, reusable micro-courses powered by Groq, Pydantic v2 validation, "
            "and local semantic retrieval."
        )
        st.subheader("Available Features")
        st.markdown(
            "- Structured course outlines (2–5 lessons)\n"
            "- Detailed lessons with exercises & hints\n"
            "- 5-question quizzes graded locally\n"
            "- PDF upload, chunking & semantic search\n"
            "- PDF-grounded lessons with page citations\n"
            "- Lesson-specific Q&A tutor chat\n"
            "- Local JSON save/load & Markdown export"
        )
        st.caption("Stage 3 · Steps 10–12 Complete")


def render_document_summary(document: ProcessedDocument) -> None:
    """Display PDF metrics and a safe plain-text chunk preview."""
    c1, c2, c3 = st.columns(3)
    c1.metric("Pages", f"{document.extracted_pages}/{document.page_count}")
    c2.metric("Words", document.word_count)
    c3.metric("Chunks", document.chunk_count)

    if document.empty_pages:
        empty_list = ", ".join(str(p) for p in document.empty_pages)
        st.warning(f"Pages with no extractable text: {empty_list}")

    with st.expander(f"Preview chunks ({document.chunk_count})"):
        for chunk in document.chunks[:5]:
            st.caption(f"{chunk.chunk_id} · Page {chunk.page_number} · {chunk.char_count} chars")
            st.text(chunk.text)


def render_search_results(query: str, results: list[Any]) -> None:
    """Display ranked semantic search passages using safe plain text."""
    st.write(f"Top {len(results)} passages for: **{plain(query)}**")
    for res in results:
        st.caption(
            f"#{res.rank} · {res.chunk_id} · Page {res.page_number} · Similarity: {res.score:.3f}"
        )
        st.text(res.text)


def render_pdf_search(document: ProcessedDocument) -> None:
    """Render the local semantic search form for the uploaded PDF."""
    key_suffix = document.fingerprint[:12]
    with st.form(key=f"pdf_search_form_{key_suffix}"):
        query = st.text_input(
            "Search uploaded PDF",
            placeholder="e.g., What does dynamically typed mean in Python?",
            key=f"pdf_search_query_{key_suffix}",
        )
        submitted = st.form_submit_button("Search PDF")

    if submitted:
        try:
            with st.spinner("Searching PDF passages locally..."):
                run_search(st.session_state, query, service=EmbeddingService())
        except RetrievalError as exc:
            st.warning(str(exc))
        except EmbeddingError as exc:
            st.error(str(exc))
        except Exception:
            logger.exception("Unexpected error during PDF search")
            st.error("Could not search the PDF due to an unexpected error.")

    outcome = current_results(st.session_state)
    if outcome is not None:
        render_search_results(outcome.query, outcome.results)


def render_course_material_note() -> None:
    """Indicate whether the currently uploaded PDF belongs to the active course."""
    if st.session_state.get(OUTLINE_KEY) is None:
        return
    required = required_source_document()
    if required is not None:
        if pdf_features_allowed():
            st.success(
                f"Reference PDF **{plain(required.filename)}** verified for this loaded course."
            )
        else:
            st.warning(
                f"This loaded course uses **{plain(required.filename)}**. "
                "Re-upload that exact PDF to enable new PDF-grounded lessons and PDF chat answers."
            )
        return

    doc = st.session_state.get(DOC_KEY)
    if isinstance(doc, ProcessedDocument):
        if material_for_course(st.session_state) is not None:
            st.caption(f"Active PDF linked to this course: {plain(doc.filename)}")
        else:
            st.caption(
                f"Loaded PDF ({plain(doc.filename)}) was uploaded after this course outline was created."
            )


def render_learning_materials() -> None:
    """Render the optional PDF upload, summary, and semantic search section."""
    with st.expander("Reference PDF (Optional)", expanded=False):
        uploaded = st.file_uploader(
            "Upload a PDF document (max 10 MB)",
            type=["pdf"],
            key=UPLOADER_KEY,
        )
        payload = (uploaded.name, uploaded.getvalue()) if uploaded is not None else None
        status = sync_learning_material(st.session_state, payload)

        if status.error:
            st.error(status.error)
        elif status.document is not None:
            st.success(f"Loaded PDF: **{plain(status.document.filename)}**")
            render_document_summary(status.document)
            render_pdf_search(status.document)

        render_course_material_note()


def render_form() -> None:
    """Render the course configuration form and generate a validated CourseOutline."""
    st.subheader("Create a New Course")
    with st.form("course_config_form"):
        topic = st.text_input(
            "Course Topic",
            placeholder="e.g., Introduction to Python",
        )
        difficulty = st.radio(
            "Difficulty",
            options=list(DIFFICULTY_LEVELS),
            index=DIFFICULTY_LEVELS.index(DEFAULT_DIFFICULTY),
            horizontal=True,
        )
        lesson_count = st.slider(
            "Number of Lessons",
            min_value=MIN_LESSONS,
            max_value=MAX_LESSONS,
            value=DEFAULT_LESSONS,
        )
        submitted = st.form_submit_button("Generate Course")

    if not submitted:
        return

    try:
        config = validate_course_config(topic, difficulty, lesson_count)
    except CourseConfigError as exc:
        for err in exc.errors:
            st.warning(err)
        keep_previous_course_notice()
        return

    try:
        with st.spinner("Generating course outline..."):
            outline = CourseGenerator().generate_outline(config)
    except GroqClientError as exc:
        st.error(redact_secrets(str(exc)))
        keep_previous_course_notice()
        return
    except CourseGenerationError as exc:
        st.error(redact_secrets(str(exc)))
        keep_previous_course_notice()
        return
    except Exception:
        logger.exception("Unexpected error generating course outline")
        st.error("An unexpected error occurred while generating the course outline.")
        keep_previous_course_notice()
        return

    # Only clear old course state AFTER the new outline has been generated and validated.
    clear_course_state()
    st.session_state[CONFIG_KEY] = config.to_dict()
    st.session_state[OUTLINE_KEY] = outline
    st.session_state[COURSE_ID_KEY] = uuid.uuid4().hex[:8]
    st.session_state[LESSONS_KEY] = {}
    st.session_state[QUIZZES_KEY] = {}
    st.session_state[RESULTS_KEY] = {}
    st.session_state[ATTEMPTS_KEY] = {}
    st.session_state[CHATS_KEY] = {}
    st.session_state[EVIDENCE_NOTICES_KEY] = {}
    attach_material_to_course(st.session_state)


def render_pdf_reference_option() -> ProcessedDocument | None:
    """Render the 'Use Uploaded PDF as Reference' toggle if allowed; return document or None."""
    required = required_source_document()
    if required is not None and not pdf_features_allowed():
        st.info(
            f"PDF-grounded generation is locked until you re-upload **{plain(required.filename)}**."
        )
        return None

    doc = st.session_state.get(DOC_KEY)
    if not isinstance(doc, ProcessedDocument):
        return None

    course_id = st.session_state.get(COURSE_ID_KEY, "default")
    use_pdf = st.checkbox(
        f"Use Uploaded PDF as Reference ({plain(doc.filename)})",
        value=False,
        key=f"use_pdf_ref_{course_id}_{doc.fingerprint[:12]}",
    )
    return doc if use_pdf else None


def generate_grounded_lesson(
    outline: CourseOutline,
    lesson_number: int,
    document: ProcessedDocument,
) -> LessonContent:
    """Build or reuse the cached search index and generate a PDF-grounded lesson."""
    service = EmbeddingService()
    index, _ = get_or_build_index(st.session_state, document, service)
    generator = GroundedLessonGenerator(embedding_service=service)
    return generator.generate_lesson(outline, lesson_number, document, index)


def generate_lesson_content(
    lesson_number: int,
    document: ProcessedDocument | None = None,
) -> bool:
    """Generate and cache lesson content if not already present."""
    st.session_state[SELECTED_LESSON_KEY] = lesson_number
    lessons = get_lesson_cache()
    if lesson_number in lessons:
        return True

    outline: CourseOutline | None = st.session_state.get(OUTLINE_KEY)
    if outline is None:
        st.error("Generate a course outline first.")
        return False

    notices = _state_dict(EVIDENCE_NOTICES_KEY)
    try:
        with st.spinner(f"Generating Lesson {lesson_number}..."):
            if document is not None:
                content = generate_grounded_lesson(outline, lesson_number, document)
            else:
                content = LessonGenerator().generate_lesson(outline, lesson_number)
    except InsufficientEvidenceError as exc:
        if document is not None:
            notices[lesson_number] = {
                "fingerprint": document.fingerprint,
                "message": str(exc),
            }
        return False
    except RetrievalError as exc:
        st.warning(str(exc))
        return False
    except EmbeddingError as exc:
        st.error(str(exc))
        return False
    except GroqClientError as exc:
        st.error(redact_secrets(str(exc)))
        return False
    except CourseGenerationError as exc:
        st.error(redact_secrets(str(exc)))
        return False
    except Exception:
        logger.exception("Unexpected error generating lesson %d", lesson_number)
        st.error("An unexpected error occurred while generating the lesson.")
        return False

    notices.pop(lesson_number, None)
    lessons[lesson_number] = content
    return True


def render_lesson_sources(content: LessonContent) -> None:
    """Display cited PDF passages with optional plain-text inspection."""
    if content.grounding is None:
        return
    st.markdown("#### Sources")
    st.caption(
        f"Reference PDF: {plain(content.grounding.source_filename)} · "
        f"Cited pages: {', '.join(str(p) for p in content.cited_pages)}"
    )
    for src in content.grounding.sources:
        st.write(
            f"- **{src.chunk_id}** — {plain(src.source_filename)}, "
            f"Page {src.page_number} (similarity {src.similarity:.2f})"
        )
        with st.expander(f"View passage {src.chunk_id}"):
            st.text(src.text)


def render_lesson_content(content: LessonContent) -> None:
    """Render a generated lesson's sections, examples, summary, exercises, and optional sources."""
    st.markdown(f"### Lesson {content.lesson_number}: {content.title}")

    if content.grounding is not None:
        pages_str = ", ".join(f"p. {p}" for p in content.cited_pages)
        if current_pdf_fingerprint() == content.grounding.document_fingerprint:
            st.caption(
                f"Grounded in {plain(content.grounding.source_filename)} ({pages_str})"
            )
        else:
            st.caption(
                f"Saved citations from {plain(content.grounding.source_filename)} "
                f"({pages_str} — PDF not currently loaded)"
            )

    st.write(content.introduction)

    source_page_map = (
        {s.chunk_id: s.page_number for s in content.grounding.sources}
        if content.grounding is not None
        else {}
    )

    for sec in content.sections:
        st.markdown(f"#### {sec.heading}")
        st.write(sec.explanation)
        st.markdown("**Example:**")
        st.code(sec.example)
        if sec.source_ids:
            refs = ", ".join(
                f"{cid} (p. {source_page_map.get(cid, '?')})" for cid in sec.source_ids
            )
            st.caption(f"Sources: {refs}")

    st.markdown("#### Summary")
    st.write(content.summary)

    st.markdown("#### Exercises")
    for idx, ex in enumerate(content.exercises, start=1):
        st.markdown(f"**Exercise {idx}:** {ex.question}")
        with st.expander(f"Hint for Exercise {idx}"):
            st.write(ex.hint)

    if content.grounding is not None:
        render_lesson_sources(content)


def generate_quiz(lesson_number: int) -> bool:
    """Generate and cache a five-question quiz for the given lesson."""
    st.session_state[SELECTED_LESSON_KEY] = lesson_number
    quizzes = _state_dict(QUIZZES_KEY)
    if lesson_number in quizzes:
        return True

    outline: CourseOutline | None = st.session_state.get(OUTLINE_KEY)
    content = get_lesson_cache().get(lesson_number)
    try:
        with st.spinner(f"Generating quiz for Lesson {lesson_number}..."):
            quiz = QuizGenerator().generate_quiz(outline, lesson_number, content)
    except GroqClientError as exc:
        st.error(redact_secrets(str(exc)))
        return False
    except CourseGenerationError as exc:
        st.error(redact_secrets(str(exc)))
        return False
    except Exception:
        logger.exception("Unexpected error generating quiz for lesson %d", lesson_number)
        st.error("An unexpected error occurred while generating the quiz.")
        return False

    quizzes[lesson_number] = quiz
    return True


def render_quiz_form(quiz: Quiz) -> None:
    """Render unanswered radio selectors and grade locally on submit."""
    prefix = quiz_widget_prefix(quiz.lesson_number)
    with st.form(key=f"{prefix}_form"):
        selected: list[int | None] = []
        for idx, q in enumerate(quiz.questions, start=1):
            st.markdown(f"**Q{idx}. {q.question}**")
            choice = st.radio(
                f"Question {idx}",
                options=list(range(len(q.options))),
                format_func=lambda opt_idx, opts=q.options: opts[opt_idx],
                index=None,
                key=f"{prefix}_q{idx}",
                label_visibility="collapsed",
            )
            selected.append(choice)
        submitted = st.form_submit_button("Submit Answers")

    if submitted:
        try:
            result = grade_quiz(quiz, selected)
        except QuizSubmissionError as exc:
            st.warning(str(exc))
            return
        _state_dict(RESULTS_KEY)[quiz.lesson_number] = result
        st.rerun()


def render_quiz_result(result: QuizResult) -> None:
    """Display local grading score, per-question feedback, and a Try Again button."""
    score_text = (
        f"Score: {result.correct_count}/{result.total_questions} ({result.percentage:.0f}%)"
    )
    if result.percentage >= 80:
        st.success(score_text)
    elif result.percentage >= 50:
        st.info(score_text)
    else:
        st.warning(score_text)

    for qr in result.question_results:
        mark = "✓" if qr.is_correct else "✗"
        st.markdown(f"**{mark} Q{qr.number}. {qr.question}**")
        st.write(f"Your answer: {qr.selected_text}")
        if not qr.is_correct:
            st.write(f"Correct answer: {qr.correct_text}")
        st.caption(f"Explanation: {qr.explanation}")

    prefix = quiz_widget_prefix(result.lesson_number)
    st.button(
        "Try Again",
        key=f"{prefix}_retake",
        on_click=retake_quiz,
        args=(result.lesson_number,),
    )


def render_quiz_section(lesson_number: int) -> None:
    """Render the quiz button, form, or graded result under a generated lesson."""
    st.markdown("#### Lesson Quiz")
    quizzes = _state_dict(QUIZZES_KEY)
    results = _state_dict(RESULTS_KEY)
    course_id = st.session_state.get(COURSE_ID_KEY, "default")

    if lesson_number not in quizzes:
        if st.button(
            "Generate Quiz",
            key=f"gen_quiz_{course_id}_l{lesson_number}",
        ):
            if generate_quiz(lesson_number):
                st.rerun()
        return

    if lesson_number in results:
        render_quiz_result(results[lesson_number])
    else:
        render_quiz_form(quizzes[lesson_number])


def render_answer_body(message: ChatMessage) -> None:
    """Render assistant message text, converting inline markers to [p. N] in PDF mode."""
    if message.mode == "pdf" and message.sources:
        st.write(readable_citations(message.content, message.sources))
        src_summary = ", ".join(
            f"{s.chunk_id} (p. {s.page_number})" for s in message.sources
        )
        st.caption(f"Sources: {src_summary}")
    else:
        st.write(message.content)
    if message.truncated:
        st.caption("Note: This answer was truncated at the token limit.")


def render_chat_message(message: ChatMessage) -> None:
    """Render a single user or assistant chat bubble."""
    with st.chat_message(message.role):
        if message.role == "assistant":
            render_answer_body(message)
        else:
            st.write(message.content)


def answer_question(
    outline: CourseOutline,
    lesson_number: int,
    content: LessonContent,
    question: str,
    history: list[ChatMessage],
    key: Any,
    document: ProcessedDocument | None,
) -> bool:
    """Call LessonChatService and store the exchange only after a complete reply."""
    st.session_state[SELECTED_LESSON_KEY] = lesson_number
    cfg = st.session_state.get(CONFIG_KEY) or {}
    topic = cfg.get("topic") or outline.title

    try:
        ctx = LessonChatContext.from_course(outline, topic, lesson_number, content)
        embed_service = EmbeddingService() if document is not None else None
        index = None
        if document is not None and embed_service is not None:
            index, _ = get_or_build_index(st.session_state, document, embed_service)
        service = LessonChatService(embedding_service=embed_service)
        with st.spinner("Thinking..."):
            reply = service.answer(
                ctx,
                question,
                history=history,
                document=document,
                index=index,
            )
    except (ChatInputError, ChatAnswerError) as exc:
        st.warning(str(exc))
        return False
    except RetrievalError as exc:
        st.warning(str(exc))
        return False
    except EmbeddingError as exc:
        st.error(str(exc))
        return False
    except GroqClientError as exc:
        st.error(redact_secrets(str(exc)))
        return False
    except CourseGenerationError as exc:
        st.error(redact_secrets(str(exc)))
        return False
    except Exception:
        logger.exception("Unexpected error during lesson chat")
        st.error("An unexpected error occurred while answering your question.")
        return False

    append_exchange(_state_dict(CHATS_KEY), key, reply.question, reply.answer)
    return True


def render_lesson_chat(
    outline: CourseOutline,
    lesson_number: int,
    content: LessonContent,
) -> None:
    """Render the per-lesson Q&A tutor chat interface."""
    st.markdown("#### Lesson Q&A Tutor")
    course_id = st.session_state.get(COURSE_ID_KEY, "default")
    doc: ProcessedDocument | None = None

    required = required_source_document()
    if required is not None and not pdf_features_allowed():
        st.caption(
            f"PDF Q&A is disabled until you re-upload **{plain(required.filename)}**. "
            "Lesson-mode chat is still available."
        )
    elif isinstance(st.session_state.get(DOC_KEY), ProcessedDocument):
        loaded_doc: ProcessedDocument = st.session_state[DOC_KEY]
        use_pdf = st.checkbox(
            f"Answer from the uploaded PDF ({plain(loaded_doc.filename)})",
            value=False,
            key=f"chat_pdf_{course_id}_l{lesson_number}_{loaded_doc.fingerprint[:12]}",
        )
        if use_pdf:
            doc = loaded_doc

    key = thread_key(
        course_id,
        content,
        document_fingerprint=doc.fingerprint if doc is not None else None,
    )
    chats = _state_dict(CHATS_KEY)
    history = get_history(chats, key)

    for msg in history:
        render_chat_message(msg)

    mode_tag = f"pdf_{doc.fingerprint[:12]}" if doc is not None else "lesson"
    with st.form(key=f"chat_form_{course_id}_l{lesson_number}_{mode_tag}", clear_on_submit=True):
        question = st.text_input(
            f"Ask about Lesson {lesson_number}",
            placeholder="Ask for a simpler explanation, another example, or a clarification...",
            key=f"chat_input_{course_id}_l{lesson_number}_{mode_tag}",
        )
        col_send, col_clear = st.columns([3, 1])
        send_clicked = col_send.form_submit_button("Ask Tutor")
        clear_clicked = col_clear.form_submit_button("Clear Chat")

    if clear_clicked:
        clear_thread(chats, key)
        st.rerun()

    if send_clicked:
        if answer_question(outline, lesson_number, content, question, history, key, doc):
            st.rerun()


def render_outline() -> None:
    """Render the active course outline, Markdown download, lessons, quizzes, and chats."""
    outline: CourseOutline | None = st.session_state.get(OUTLINE_KEY)
    if outline is None:
        return

    drop_stale_grounded_lessons()
    prune_stale_chats()

    st.subheader(outline.title)
    st.caption(f"Difficulty: {outline.difficulty} · {len(outline.lessons)} lessons")
    st.write(outline.description)

    st.markdown("**Course Learning Objectives:**")
    for obj in outline.learning_objectives:
        st.markdown(f"- {obj}")

    cfg = st.session_state.get(CONFIG_KEY) or {}
    topic = cfg.get("topic") or outline.title
    lessons = get_lesson_cache()
    quizzes = _state_dict(QUIZZES_KEY)

    md_text = course_to_markdown(outline, topic, lessons, quizzes)
    st.download_button(
        label="Download Course as Markdown",
        data=md_text,
        file_name=course_filename(outline.title),
        mime="text/markdown",
        key=f"download_md_{st.session_state.get(COURSE_ID_KEY, 'default')}",
    )

    ref_doc = render_pdf_reference_option()
    selected_lesson = st.session_state.get(SELECTED_LESSON_KEY)
    course_id = st.session_state.get(COURSE_ID_KEY, "default")

    for item in outline.lessons:
        num = item.lesson_number
        is_expanded = selected_lesson == num
        with st.expander(f"Lesson {num}: {item.title}", expanded=is_expanded):
            st.write(item.description)
            st.markdown("**Objectives:**")
            for obj in item.learning_objectives:
                st.markdown(f"- {obj}")

            if num in lessons:
                content = lessons[num]
                render_lesson_content(content)
                render_quiz_section(num)
                render_lesson_chat(outline, num, content)
            else:
                notice = current_evidence_notice(num)
                if notice:
                    st.warning(notice)
                    if st.button(
                        "Generate Without PDF",
                        key=f"gen_lesson_nopdf_{course_id}_l{num}",
                    ):
                        if generate_lesson_content(num, document=None):
                            st.rerun()

                if st.button(
                    "Generate Lesson Content",
                    key=f"gen_lesson_{course_id}_l{num}",
                ):
                    if generate_lesson_content(num, document=ref_doc):
                        st.rerun()


def render_saved_courses(store: CourseStore | None = None) -> None:
    """Render the Saved Courses panel: Save/Update, unsaved-changes notice, listing, and Load."""
    course_store = store or CourseStore()
    st.subheader("Saved Courses")

    flash = st.session_state.pop(SAVE_FLASH_KEY, None)
    if flash:
        st.success(flash)

    outline: CourseOutline | None = st.session_state.get(OUTLINE_KEY)
    if outline is not None:
        saved_id = st.session_state.get(SAVED_ID_KEY)
        saved_hash = st.session_state.get(SAVED_HASH_KEY)
        has_unsaved = False
        if saved_id and saved_hash:
            try:
                current_hash = current_saved_course(saved_id).content_hash()
                has_unsaved = current_hash != saved_hash
            except Exception:
                has_unsaved = True

        btn_label = "Update Saved Course" if saved_id else "Save Course"
        if has_unsaved:
            st.info("You have unsaved changes to this course.")
        if st.button(btn_label, key="save_or_update_course_btn"):
            if save_current_course(course_store):
                st.rerun()

    listing = course_store.list_courses()
    for bad_name, reason in listing.damaged:
        st.warning(f"Skipped damaged saved file `{plain(bad_name)}`: {reason}")

    if not listing.courses:
        st.caption("No saved courses yet.")
        return

    labels: dict[str, str] = {}
    ids: list[str] = []
    for summary in listing.courses:
        pdf_tag = f" · PDF: {summary.source_filename}" if summary.is_pdf_based else ""
        updated_str = summary.updated_at.strftime("%Y-%m-%d %H:%M UTC")
        labels[summary.course_id] = (
            f"{summary.title} ({summary.difficulty}) — "
            f"{summary.generated_lessons}/{summary.total_lessons} lessons, "
            f"{summary.quiz_count} quizzes{pdf_tag} · {updated_str} [{summary.course_id[:8]}]"
        )
        ids.append(summary.course_id)

    chosen_id = st.selectbox(
        "Select a saved course to load",
        options=ids,
        format_func=lambda cid: labels[cid],
        key="saved_course_selector",
    )

    if st.button("Load Selected Course", key="load_selected_course_btn"):
        try:
            loaded = course_store.load(chosen_id)
        except (
            CourseNotFoundError,
            CourseFileTooLargeError,
            CorruptedCourseFileError,
            UnsupportedSchemaVersionError,
            InvalidCourseIdError,
            CourseStorageError,
        ) as exc:
            st.error(str(exc))
            return
        restore_saved_course(loaded)
        st.session_state[SAVE_FLASH_KEY] = (
            f"Loaded saved course **{plain(loaded.outline.title)}**."
        )
        st.rerun()


def main() -> None:
    """Application entry point."""
    st.set_page_config(page_title="Mini ClassBuild", layout="centered")
    render_sidebar()
    render_header()
    render_learning_materials()
    saved_panel_container = st.container()
    render_form()
    render_outline()
    with saved_panel_container:
        render_saved_courses()


if __name__ == "__main__":
    main()
