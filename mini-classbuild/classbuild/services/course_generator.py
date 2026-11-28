"""Service that generates and validates structured course outlines."""

from __future__ import annotations

import logging
from typing import Any

from pydantic import ValidationError

from classbuild.course_config import CourseConfig
from classbuild.llm import GroqClient
from classbuild.models.course import CourseOutline, validate_outline
from classbuild.services.structured_output import (
    ContentValidationError,
    describe_validation_error,
    request_structured_json,
    strict_schema,
)

logger = logging.getLogger(__name__)

SCHEMA_NAME = "course_outline"
MAX_COMPLETION_TOKENS = 3000
REASONING_EFFORT = "low"

SYSTEM_PROMPT = (
    "You are an expert instructional designer creating a structured course outline. "
    "Stay strictly on the requested topic and match the requested difficulty level. "
    "Order lessons logically from introductory to advanced concepts, with distinct, "
    "non-repeating lesson titles and practical, measurable learning objectives. "
    "Return ONLY valid JSON matching the provided schema."
)

RETRY_SYSTEM_PROMPT = (
    "Return ONLY a concise, valid JSON object for the course outline matching the schema. "
    "Ensure exact lesson count, sequential lesson numbers starting at 1, unique lesson titles, "
    "and 3-5 course objectives with 2-3 objectives per lesson."
)


class OutlineValidationError(ContentValidationError):
    """Raised when generated outline JSON fails schema or request validation."""


def build_prompt(config: CourseConfig) -> str:
    """Build the user prompt for generating a course outline."""
    return (
        f"Create a structured course outline for the topic: {config.topic}\n"
        f"Difficulty level: {config.difficulty}\n"
        f"Include exactly {config.lesson_count} lessons, numbered 1 to {config.lesson_count}.\n"
        "Provide 3 to 5 course learning objectives and 2 to 3 learning objectives per lesson. "
        "Every lesson must have a distinct title."
    )


def outline_json_schema() -> dict[str, Any]:
    """Return the strict-mode compatible JSON schema for CourseOutline."""
    return strict_schema(CourseOutline.model_json_schema())


class CourseGenerator:
    """Generates validated CourseOutline instances via Groq."""

    def __init__(self, client: Any = None) -> None:
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = GroqClient()
        return self._client

    def generate_outline(self, config: CourseConfig) -> CourseOutline:
        """Generate and validate a CourseOutline matching config."""
        raw = request_structured_json(
            self.client,
            prompt=build_prompt(config),
            schema=outline_json_schema(),
            schema_name=SCHEMA_NAME,
            system_prompts=(SYSTEM_PROMPT, RETRY_SYSTEM_PROMPT),
            max_completion_tokens=MAX_COMPLETION_TOKENS,
            reasoning_effort=REASONING_EFFORT,
            logger=logger,
            what="course outline",
            advice="Please try generating the course outline again.",
        )
        try:
            return validate_outline(
                raw,
                expected_lesson_count=config.lesson_count,
                expected_difficulty=config.difficulty,
            )
        except ValidationError as exc:
            problems = describe_validation_error(exc)
            logger.warning("Outline validation failed: %s", "; ".join(problems))
            raise OutlineValidationError(
                "The generated course outline did not meet the required structure: "
                + "; ".join(problems),
                problems=problems,
            ) from exc
