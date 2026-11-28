"""Service that generates a five-question multiple-choice quiz from lesson content."""

from __future__ import annotations

import logging
from typing import Any

from pydantic import ValidationError

from classbuild.llm import GroqClient
from classbuild.models.course import CourseOutline, LessonOutline
from classbuild.models.lesson import LessonContent
from classbuild.models.quiz import OPTION_COUNT, QUESTION_COUNT, Quiz, validate_quiz
from classbuild.services.lesson_generator import find_lesson
from classbuild.services.structured_output import (
    ContentValidationError,
    CourseGenerationError,
    describe_validation_error,
    request_structured_json,
    strict_schema,
)

logger = logging.getLogger(__name__)

SCHEMA_NAME = "lesson_quiz"
MAX_COMPLETION_TOKENS = 3000
REASONING_EFFORT = "low"

SYSTEM_PROMPT = (
    f"You are an assessment writer creating a {QUESTION_COUNT}-question multiple-choice quiz. "
    f"Write exactly {QUESTION_COUNT} different questions, each with exactly {OPTION_COUNT} distinct options, "
    "exactly one correct answer (index 0 to 3), and a clear explanation. "
    "Test only concepts taught in the provided lesson content, mixing conceptual understanding "
    "and practical application, with no trick questions. Return ONLY valid JSON matching the schema."
)

RETRY_SYSTEM_PROMPT = (
    f"Return ONLY valid JSON with exactly {QUESTION_COUNT} distinct questions, "
    f"{OPTION_COUNT} distinct options each, correct_answer in 0..{OPTION_COUNT - 1}, "
    "and an explanation for every question."
)


class QuizPrerequisiteError(CourseGenerationError):
    """Raised when lesson content is missing or does not match the selected lesson."""


class QuizValidationError(ContentValidationError):
    """Raised when generated quiz JSON fails schema or lesson-match validation."""


def build_quiz_prompt(
    outline: CourseOutline,
    lesson: LessonOutline,
    content: LessonContent,
) -> str:
    """Build the user prompt from course metadata and full generated lesson text."""
    objs = "\n".join(f"- {obj}" for obj in lesson.learning_objectives)
    sections_text = "\n\n".join(
        f"Section: {sec.heading}\nExplanation: {sec.explanation}\nExample: {sec.example}"
        for sec in content.sections
    )
    return (
        f"Course: {outline.title} ({outline.difficulty})\n"
        f"Lesson {lesson.lesson_number}: {lesson.title}\n"
        f"Lesson Objectives:\n{objs}\n\n"
        f"Introduction:\n{content.introduction}\n\n"
        f"{sections_text}\n\n"
        f"Summary:\n{content.summary}\n\n"
        f"Create exactly {QUESTION_COUNT} multiple-choice questions for "
        f"lesson_number={lesson.lesson_number} and lesson_title='{lesson.title}'."
    )


def quiz_json_schema(lesson: LessonOutline) -> dict[str, Any]:
    """Return strict Quiz JSON schema pinned to the selected lesson and valid answer indices."""
    schema = strict_schema(Quiz.model_json_schema())
    props = schema.get("properties", {})
    if "lesson_number" in props:
        props["lesson_number"] = {"type": "integer", "enum": [lesson.lesson_number]}
    if "lesson_title" in props:
        props["lesson_title"] = {"type": "string", "enum": [lesson.title]}

    defs = schema.get("$defs", {})
    question_def = defs.get("Question")
    if isinstance(question_def, dict):
        q_props = question_def.get("properties", {})
        if "correct_answer" in q_props:
            q_props["correct_answer"] = {
                "type": "integer",
                "enum": list(range(OPTION_COUNT)),
            }
    return schema


class QuizGenerator:
    """Generates validated Quiz instances via Groq."""

    def __init__(self, client: Any = None) -> None:
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = GroqClient()
        return self._client

    def generate_quiz(
        self,
        outline: CourseOutline | None,
        lesson_number: int,
        content: LessonContent | None,
    ) -> Quiz:
        """Verify prerequisites, request quiz JSON, and validate the resulting Quiz."""
        lesson = find_lesson(outline, lesson_number)
        assert outline is not None

        if content is None:
            raise QuizPrerequisiteError(
                f"Generate content for Lesson {lesson_number} before creating its quiz."
            )
        if content.lesson_number != lesson.lesson_number:
            raise QuizPrerequisiteError(
                f"Provided content belongs to Lesson {content.lesson_number}, "
                f"not Lesson {lesson.lesson_number}."
            )

        raw = request_structured_json(
            self.client,
            prompt=build_quiz_prompt(outline, lesson, content),
            schema=quiz_json_schema(lesson),
            schema_name=SCHEMA_NAME,
            system_prompts=(SYSTEM_PROMPT, RETRY_SYSTEM_PROMPT),
            max_completion_tokens=MAX_COMPLETION_TOKENS,
            reasoning_effort=REASONING_EFFORT,
            logger=logger,
            what=f"quiz for lesson {lesson.lesson_number}",
            advice="Please try generating the quiz again.",
        )
        try:
            return validate_quiz(
                raw,
                expected_lesson_number=lesson.lesson_number,
                expected_title=lesson.title,
            )
        except ValidationError as exc:
            problems = describe_validation_error(exc)
            logger.warning("Quiz validation failed: %s", "; ".join(problems))
            raise QuizValidationError(
                "The generated quiz did not meet the required structure: "
                + "; ".join(problems),
                problems=problems,
            ) from exc
