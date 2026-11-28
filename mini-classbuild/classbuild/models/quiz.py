"""Pydantic v2 schemas for five-question multiple-choice quizzes."""

from __future__ import annotations

from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    ValidationInfo,
    field_validator,
    model_validator,
)

from classbuild.models.course import NonEmptyStr

QUESTION_COUNT = 5
OPTION_COUNT = 4


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


class Question(BaseModel):
    """One multiple-choice question with four distinct options."""

    model_config = ConfigDict(extra="forbid")

    question: NonEmptyStr
    options: list[NonEmptyStr] = Field(min_length=OPTION_COUNT, max_length=OPTION_COUNT)
    correct_answer: StrictInt = Field(ge=0, le=OPTION_COUNT - 1)
    explanation: NonEmptyStr

    @field_validator("options")
    @classmethod
    def options_must_be_distinct(cls, options: list[str]) -> list[str]:
        seen: set[str] = set()
        for opt in options:
            key = _normalize(opt)
            if key in seen:
                raise ValueError(f"Options must be distinct (duplicate option: '{opt}').")
            seen.add(key)
        return options


class Quiz(BaseModel):
    """A five-question multiple-choice quiz tied to a specific lesson."""

    model_config = ConfigDict(extra="forbid")

    lesson_number: StrictInt = Field(ge=1)
    lesson_title: NonEmptyStr
    questions: list[Question] = Field(min_length=QUESTION_COUNT, max_length=QUESTION_COUNT)

    @model_validator(mode="after")
    def questions_must_be_distinct(self) -> Quiz:
        seen: set[str] = set()
        for q in self.questions:
            key = _normalize(q.question)
            if key in seen:
                raise ValueError(
                    f"Quiz questions must be distinct (duplicate question: '{q.question}')."
                )
            seen.add(key)
        return self

    @model_validator(mode="after")
    def check_matches_selected_lesson(self, info: ValidationInfo) -> Quiz:
        context = info.context or {}
        expected_number = context.get("expected_lesson_number")
        if expected_number is not None and self.lesson_number != expected_number:
            raise ValueError(
                f"Expected lesson_number {expected_number}, got {self.lesson_number}."
            )
        expected_title = context.get("expected_title")
        if expected_title is not None and _normalize(self.lesson_title) != _normalize(
            expected_title
        ):
            raise ValueError(
                f"Expected lesson_title '{expected_title}', got '{self.lesson_title}'."
            )
        return self


def validate_quiz(
    data: Any,
    expected_lesson_number: int | None = None,
    expected_title: str | None = None,
) -> Quiz:
    """Validate decoded quiz JSON against Quiz and selected lesson."""
    context: dict[str, Any] = {}
    if expected_lesson_number is not None:
        context["expected_lesson_number"] = expected_lesson_number
    if expected_title is not None:
        context["expected_title"] = expected_title
    return Quiz.model_validate(data, context=context)
