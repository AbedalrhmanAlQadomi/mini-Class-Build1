"""Pydantic v2 schemas for structured course outlines."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StringConstraints,
    ValidationInfo,
    model_validator,
)

Difficulty = Literal["Beginner", "Intermediate", "Advanced"]
NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def _normalize_title(text: str) -> str:
    return " ".join(text.lower().split())


class LessonOutline(BaseModel):
    """Single lesson entry inside a course outline."""

    model_config = ConfigDict(extra="forbid")

    lesson_number: StrictInt = Field(ge=1)
    title: NonEmptyStr
    description: NonEmptyStr
    learning_objectives: list[NonEmptyStr] = Field(min_length=2, max_length=3)


class CourseOutline(BaseModel):
    """Complete structured course outline validated by Pydantic."""

    model_config = ConfigDict(extra="forbid")

    title: NonEmptyStr
    description: NonEmptyStr
    difficulty: Difficulty
    learning_objectives: list[NonEmptyStr] = Field(min_length=3, max_length=5)
    lessons: list[LessonOutline] = Field(min_length=1)

    @model_validator(mode="after")
    def check_lesson_numbers(self) -> CourseOutline:
        expected = list(range(1, len(self.lessons) + 1))
        actual = [lesson.lesson_number for lesson in self.lessons]
        if actual != expected:
            raise ValueError(
                f"Lesson numbers must be sequential starting at 1 ({expected}), got {actual}."
            )
        return self

    @model_validator(mode="after")
    def check_unique_lesson_titles(self) -> CourseOutline:
        seen: set[str] = set()
        for lesson in self.lessons:
            key = _normalize_title(lesson.title)
            if key in seen:
                raise ValueError(
                    f"Lesson titles must be different (duplicate title: '{lesson.title}')."
                )
            seen.add(key)
        return self

    @model_validator(mode="after")
    def check_matches_request(self, info: ValidationInfo) -> CourseOutline:
        context = info.context or {}
        expected_count = context.get("expected_lesson_count")
        if expected_count is not None and len(self.lessons) != expected_count:
            raise ValueError(
                f"Expected exactly {expected_count} lessons, got {len(self.lessons)}."
            )
        expected_difficulty = context.get("expected_difficulty")
        if expected_difficulty is not None and self.difficulty != expected_difficulty:
            raise ValueError(
                f"Expected difficulty '{expected_difficulty}', got '{self.difficulty}'."
            )
        return self


def validate_outline(
    data: Any,
    expected_lesson_count: int | None = None,
    expected_difficulty: str | None = None,
) -> CourseOutline:
    """Validate decoded outline JSON against CourseOutline and request constraints."""
    context: dict[str, Any] = {}
    if expected_lesson_count is not None:
        context["expected_lesson_count"] = expected_lesson_count
    if expected_difficulty is not None:
        context["expected_difficulty"] = expected_difficulty
    return CourseOutline.model_validate(data, context=context)
