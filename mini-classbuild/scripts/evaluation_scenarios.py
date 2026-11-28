"""Baseline 25 offline evaluation scenarios mapped to real unittest IDs."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Scenario:
    """One verifiable user-facing behaviour linked to its proving unit tests."""

    number: int
    name: str
    category: str
    checks: str
    tests: list[str]


T = "tests."

SCENARIOS: list[Scenario] = [
    # 1. Outlines (3)
    Scenario(
        1,
        "Valid course outline accepted",
        "Outlines",
        "A well-formed outline passes validation with whitespace stripped.",
        [
            T + "test_course_models.ValidOutlineTests.test_valid_outline_passes",
            T + "test_course_models.ValidOutlineTests.test_whitespace_is_stripped",
        ],
    ),
    Scenario(
        2,
        "Exact lesson count and sequential numbering",
        "Outlines",
        "Outlines with the wrong lesson count, no lessons, or non-sequential numbers are rejected.",
        [
            T + "test_course_models.RejectedOutlineTests.test_wrong_lesson_count",
            T + "test_course_models.RejectedOutlineTests.test_no_lessons",
            T + "test_course_models.RejectedOutlineTests.test_nonsequential_lesson_numbers",
        ],
    ),
    Scenario(
        3,
        "Unique lesson titles enforced",
        "Outlines",
        "Duplicate lesson titles are rejected even when case or spacing differs.",
        [
            T + "test_reliability.AuditRuleTests.test_duplicate_lesson_titles_rejected",
        ],
    ),
    # 2. Structured Output (3)
    Scenario(
        4,
        "Strict JSON schema compatibility",
        "Structured Output",
        "Generated schemas enforce strict mode, required properties, and no unsent keywords.",
        [
            T + "test_course_generator.SchemaTests.test_schema_is_strict_mode_friendly",
            T + "test_course_generator.GenerateJsonTests.test_strict_schema_mode_for_gpt_oss",
        ],
    ),
    Scenario(
        5,
        "Single bounded JSON retry",
        "Structured Output",
        "Invalid or truncated JSON is retried at most once and then raises a friendly error.",
        [
            T + "test_course_generator.RetryTests.test_first_attempt_fails_second_succeeds",
            T + "test_course_generator.RetryTests.test_truncated_output_is_retried",
            T + "test_course_generator.RetryTests.test_both_attempts_fail",
        ],
    ),
    Scenario(
        6,
        "Validation failures never retried",
        "Structured Output",
        "Valid JSON that breaks Pydantic rules fails immediately without a second API call.",
        [
            T + "test_course_generator.ValidationTests.test_wrong_lesson_count_rejected_without_retry",
            T + "test_lesson_generator.LessonGeneratorTests.test_invalid_content_not_retried",
        ],
    ),
    # 3. Lessons (3)
    Scenario(
        7,
        "Valid lesson structure and exercise counts",
        "Lessons",
        "Lessons require 2-4 sections, exactly 2 exercises, and no extra fields.",
        [
            T + "test_lesson_generator.LessonModelTests.test_valid_lesson_passes",
            T + "test_lesson_generator.LessonModelTests.test_section_and_exercise_counts",
            T + "test_lesson_generator.LessonModelTests.test_extra_fields_rejected",
        ],
    ),
    Scenario(
        8,
        "Lesson matches selected outline item",
        "Lessons",
        "Lesson generation pins and verifies the selected lesson number and title.",
        [
            T + "test_lesson_generator.LessonModelTests.test_wrong_lesson_number_rejected",
            T + "test_lesson_generator.LessonModelTests.test_wrong_title_rejected",
            T + "test_lesson_generator.LessonGeneratorTests.test_schema_pins_selected_lesson",
        ],
    ),
    Scenario(
        9,
        "Invalid lesson selection blocked before API call",
        "Lessons",
        "Missing outlines or out-of-range lesson numbers fail before calling Groq.",
        [
            T + "test_lesson_generator.LessonGeneratorTests.test_missing_outline",
            T + "test_lesson_generator.LessonGeneratorTests.test_invalid_lesson_selection",
        ],
    ),
    # 4. Quizzes (3)
    Scenario(
        10,
        "Five-question quiz schema and distinct options",
        "Quizzes",
        "Quizzes require 5 unique questions with 4 distinct options and a strict 0-3 answer index.",
        [
            T + "test_quiz.QuizModelTests.test_valid_quiz_passes",
            T + "test_quiz.QuizModelTests.test_duplicate_options_rejected",
            T + "test_quiz.QuizModelTests.test_duplicate_questions_rejected",
            T + "test_quiz.QuizModelTests.test_invalid_correct_answer_rejected",
        ],
    ),
    Scenario(
        11,
        "Local Python quiz grading",
        "Quizzes",
        "Quiz answers are graded locally with accurate scores, feedback, and validation.",
        [
            T + "test_quiz.GradingTests.test_all_correct_is_100",
            T + "test_quiz.GradingTests.test_three_correct_is_60",
            T + "test_quiz.GradingTests.test_incomplete_submission_rejected",
            T + "test_quiz.GradingTests.test_invalid_answer_indices_rejected",
        ],
    ),
    Scenario(
        12,
        "Quiz prerequisites checked before API call",
        "Quizzes",
        "Quiz generation requires matching lesson content before calling Groq.",
        [
            T + "test_quiz.QuizGeneratorTests.test_prerequisites_checked_before_api_call",
            T + "test_quiz.QuizGeneratorTests.test_generates_quiz_from_lesson_content",
        ],
    ),
    # 5. RAG Citations (4)
    Scenario(
        13,
        "Safe PDF ingestion and page-aware chunking",
        "RAG Citations",
        "PDF uploads enforce size/type/text checks and produce page-bounded overlapping chunks.",
        [
            T + "test_pdf_processor.PDFProcessorTests.test_valid_multipage_pdf_processed",
            T + "test_pdf_processor.PDFProcessorTests.test_invalid_and_oversized_uploads_rejected",
            T + "test_chunker.ChunkerTests.test_chunks_never_span_pages",
        ],
    ),
    Scenario(
        14,
        "Local semantic retrieval and index caching",
        "RAG Citations",
        "Cosine similarity ranks relevant passages accurately and reuses cached document embeddings.",
        [
            T + "test_retrieval.RetrievalTests.test_cosine_similarity_known_values",
            T + "test_retrieval.RetrievalTests.test_top_k_ordering_and_metadata",
            T + "test_retrieval.RetrievalTests.test_index_cached_and_invalidated_on_pdf_change",
        ],
    ),
    Scenario(
        15,
        "Grounded lesson evidence gates and citation validation",
        "RAG Citations",
        "Grounded lessons stop on insufficient evidence, allow one citation retry, and reject invented citations.",
        [
            T + "test_grounded_lessons.GroundedLessonTests.test_grounded_lesson_with_valid_citations",
            T + "test_grounded_lessons.GroundedLessonTests.test_low_similarity_stops_before_groq",
            T + "test_grounded_lessons.GroundedLessonTests.test_citation_regeneration_once",
            T + "test_grounded_lessons.GroundedLessonTests.test_invented_or_tampered_citations_rejected",
        ],
    ),
    Scenario(
        16,
        "Uncited page mentions rejected in grounded lessons",
        "RAG Citations",
        "A grounded lesson mentioning a page number absent from its citations is rejected.",
        [
            T + "test_reliability.AuditRuleTests.test_uncited_page_mention_in_grounded_lesson_rejected",
        ],
    ),
    # 6. Chatbot (3)
    Scenario(
        17,
        "Lesson-mode Q&A with bounded history",
        "Chatbot",
        "Lesson chat sends full lesson context with bounded recent history and validates input.",
        [
            T + "test_lesson_chat.LessonChatTests.test_lesson_mode_sends_context_and_bounded_history",
            T + "test_lesson_chat.LessonChatTests.test_invalid_question_rejected_before_api_call",
        ],
    ),
    Scenario(
        18,
        "PDF-mode Q&A with verified citations and refusal",
        "Chatbot",
        "PDF chat cites retrieved pages, refuses unsupported topics without Groq, and rejects uncited pages.",
        [
            T + "test_lesson_chat.LessonChatTests.test_pdf_mode_returns_valid_citations",
            T + "test_lesson_chat.LessonChatTests.test_pdf_mode_insufficient_evidence_skips_groq",
            T + "test_lesson_chat.LessonChatTests.test_pdf_mode_rejects_uncited_page_mentions",
        ],
    ),
    Scenario(
        19,
        "Isolated per-lesson chat threads",
        "Chatbot",
        "Chat threads stay separate by course, lesson, lesson version, and PDF mode.",
        [
            T + "test_lesson_chat.ChatStateTests.test_threads_isolated_and_pdf_pruned_on_change",
        ],
    ),
    # 7. Errors and Retries (3)
    Scenario(
        20,
        "Bounded SDK retries for temporary HTTP errors",
        "Errors and Retries",
        "Temporary failures retry once by default, 400/401/403/404 never retry, and GROQ_MAX_RETRIES is clamped 0-3.",
        [
            T + "test_reliability.RetryBudgetTests.test_temporary_500_retried_once_by_default",
            T + "test_reliability.RetryBudgetTests.test_client_errors_4xx_never_retried",
            T + "test_reliability.RetryBudgetTests.test_groq_max_retries_configurable_and_clamped",
        ],
    ),
    Scenario(
        21,
        "Combined SDK and JSON retry request budget",
        "Errors and Retries",
        "Combined HTTP retries and JSON retries stay strictly within the configured upper bound.",
        [
            T + "test_reliability.RetryBudgetTests.test_combined_sdk_and_json_retry_budget",
        ],
    ),
    Scenario(
        22,
        "API key redaction and readable timeout errors",
        "Errors and Retries",
        "Displayed errors never leak Groq API keys and timeouts produce readable messages.",
        [
            T + "test_reliability.SecretRedactionTests.test_api_key_redacted_from_errors",
            T + "test_reliability.SecretRedactionTests.test_timeout_gives_readable_error",
        ],
    ),
    # 8. State (1)
    Scenario(
        23,
        "Previous valid course preserved on failed request",
        "State",
        "When a new course request fails, the previous valid course remains displayed with a clear notice.",
        [
            T + "test_app.AppTests.test_failed_request_keeps_previous_course",
            T + "test_app.SaveLoadAppTests.test_loaded_pdf_course_blocks_unrelated_pdf",
        ],
    ),
    # 9. Saving and Loading (2)
    Scenario(
        24,
        "Safe local JSON save, load, and security checks",
        "Saving and Loading",
        "Courses save atomically, reject damaged/oversized/traversal files, and never store secrets or chats.",
        [
            T + "test_persistence.CourseStoreTests.test_save_load_update_roundtrip",
            T + "test_persistence.CourseStoreTests.test_safety_checks_damaged_traversal_version_size",
            T + "test_persistence.CourseStoreTests.test_no_secrets_chats_answers_or_vectors_saved",
        ],
    ),
    Scenario(
        25,
        "Offline Markdown export with separate Answer Key",
        "Saving and Loading",
        "Markdown export preserves lesson order, marks ungenerated lessons, cites sources, and separates the Answer Key.",
        [
            T + "test_persistence.MarkdownExportTests.test_full_markdown_export_and_answer_key",
            T + "test_persistence.MarkdownExportTests.test_safe_filename_generation",
        ],
    ),
]
