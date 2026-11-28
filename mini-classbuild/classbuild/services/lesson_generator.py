"""Service that generates full educational content for a selected lesson."""

from __future__ import annotations

import copy
import logging
from typing import Any

from pydantic import ValidationError

from classbuild.llm import GroqClient
from classbuild.models.course import CourseOutline, LessonOutline
from classbuild.models.lesson import LessonContent, validate_lesson
from classbuild.services.structured_output import (
    ContentValidationError,
    CourseGenerationError,
    describe_validation_error,
    request_structured_json,
    strict_schema,
)

logger = logging.getLogger(__name__)

SCHEMA_NAME = "lesson_content"
MAX_COMPLETION_TOKENS = 4000
REASONING_EFFORT = "low"

SYSTEM_PROMPT = (
    "You are an expert educator writing a clear, practical lesson (~400-700 words). "
    "Structure the lesson with an engaging introduction, 2 to 4 teaching sections "
    "(each with a heading, clear explanation, and a concrete code or real-world example), "
    "a concise summary, and exactly 2 practical exercises with helpful hints. "
    "Do not include a quiz. Return ONLY valid JSON matching the schema."
)

RETRY_SYSTEM_PROMPT = (
    "Return ONLY valid JSON for the lesson matching the exact lesson_number and title. "
    "Include introduction, 2-4 sections (heading, explanation, example), summary, "
    "and exactly 2 exercises (question, hint)."
)


class LessonSelectionError(CourseGenerationError):
    """Raised when no outline exists or the requested lesson number is out of range."""


class LessonValidationError(ContentValidationError):
    """Raised when generated lesson JSON fails schema or lesson-match validation."""


def find_lesson(outline: CourseOutline | None, lesson_number: int) -> LessonOutline:
    """Look up a lesson in outline by number, or raise LessonSelectionError."""
    if outline is None:
        raise LessonSelectionError("Generate a course outline before selecting a lesson.")
    for lesson in outline.lessons:
        if lesson.lesson_number == lesson_number:
            return lesson
    available = ", ".join(str(item.lesson_number) for item in outline.lessons)
    raise LessonSelectionError(
        f"Lesson {lesson_number} is not in this course outline. Available lessons: {available}."
    )


def build_lesson_prompt(outline: CourseOutline, lesson: LessonOutline) -> str:
    """Build the user prompt for generating a single lesson with full course context."""
    course_objs = "\n".join(f"- {obj}" for obj in outline.learning_objectives)
    lesson_objs = "\n".join(f"- {obj}" for obj in lesson.learning_objectives)
    other_titles = [
        f"Lesson {item.lesson_number}: {item.title}"
        for item in outline.lessons
        if item.lesson_number != lesson.lesson_number
    ]
    others_block = "\n".join(f"- {t}" for t in other_titles) or "- (None)"

    return (
        f"Course Title: {outline.title}\n"
        f"Difficulty: {outline.difficulty}\n"
        f"Course Learning Objectives:\n{course_objs}\n\n"
        f"Other lessons in this course (avoid repeating their core topics):\n{others_block}\n\n"
        f"Selected Lesson Number: {lesson.lesson_number}\n"
        f"Selected Lesson Title: {lesson.title}\n"
        f"Lesson Description: {lesson.description}\n"
        f"Lesson Objectives:\n{lesson_objs}\n\n"
        f"Use exact lesson_number={lesson.lesson_number} and exact title='{lesson.title}'."
    )


def _without_source_fields(schema: dict[str, Any]) -> dict[str, Any]:
    """Strip PDF grounding/source_ids fields so ordinary lessons never emit citations."""
    cleaned = copy.deepcopy(schema)
    props = cleaned.get("properties")
    if isinstance(props, dict):
        props.pop("grounding", None)
        cleaned["required"] = [k for k in cleaned.get("required", []) if k != "grounding"]

    defs = cleaned.get("$defs")
    if isinstance(defs, dict):
        defs.pop("LessonGrounding", None)
        defs.pop("SourceReference", None)
        section_def = defs.get("LessonSection")
        if isinstance(section_def, dict):
            sec_props = section_def.get("properties")
            if isinstance(sec_props, dict):
                sec_props.pop("source_ids", None)
            section_def["required"] = [
                k for k in section_def.get("required", []) if k != "source_ids"
            ]
    return cleaned


def lesson_json_schema(lesson: LessonOutline) -> dict[str, Any]:
    """Return strict LessonContent JSON schema pinned to the selected lesson without source fields."""
    schema = strict_schema(LessonContent.model_json_schema())
    schema = _without_source_fields(schema)
    props = schema.get("properties", {})
    if "lesson_number" in props:
        props["lesson_number"] = {"type": "integer", "enum": [lesson.lesson_number]}
    if "title" in props:
        props["title"] = {"type": "string", "enum": [lesson.title]}
    return schema


class LessonGenerator:
    """Generates validated ordinary LessonContent instances via Groq."""

    def __init__(self, client: Any = None) -> None:
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = GroqClient()
        return self._client

    def generate_lesson(
        self, outline: CourseOutline | None, lesson_number: int
    ) -> LessonContent:
        """Generate and validate full content for the selected lesson."""
        lesson = find_lesson(outline, lesson_number)
        assert outline is not None

        raw = request_structured_json(
            self.client,
            prompt=build_lesson_prompt(outline, lesson),
            schema=lesson_json_schema(lesson),
            schema_name=SCHEMA_NAME,
            system_prompts=(SYSTEM_PROMPT, RETRY_SYSTEM_PROMPT),
            max_completion_tokens=MAX_COMPLETION_TOKENS,
            reasoning_effort=REASONING_EFFORT,
            logger=logger,
            what=f"lesson {lesson.lesson_number}",
            advice="Please try generating the lesson again.",
        )
        try:
            return validate_lesson(
                raw,
                expected_lesson_number=lesson.lesson_number,
                expected_title=lesson.title,
            )
        except ValidationError as exc:
            problems = describe_validation_error(exc)
            logger.warning("Lesson validation failed: %s", "; ".join(problems))
            raise LessonValidationError(
                "The generated lesson did not meet the required structure: "
                + "; ".join(problems),
                problems=problems,
            ) from exc
