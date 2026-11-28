"""Local Python quiz grading without any AI or Streamlit dependency."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from classbuild.models.quiz import OPTION_COUNT, Quiz


class QuizSubmissionError(ValueError):
    """Raised when quiz answers are incomplete or contain invalid option indices."""

    def __init__(self, message: str, *, unanswered: list[int] | None = None) -> None:
        super().__init__(message)
        self.unanswered = list(unanswered or [])


@dataclass(frozen=True)
class QuestionResult:
    """Grading outcome for a single quiz question."""

    number: int
    question: str
    options: tuple[str, ...]
    selected_answer: int
    correct_answer: int
    is_correct: bool
    explanation: str

    @property
    def selected_text(self) -> str:
        return self.options[self.selected_answer]

    @property
    def correct_text(self) -> str:
        return self.options[self.correct_answer]


@dataclass(frozen=True)
class QuizResult:
    """Grading outcome for an entire five-question quiz."""

    lesson_number: int
    correct_count: int
    total_questions: int
    percentage: float
    question_results: tuple[QuestionResult, ...]


def _is_valid_index(value: Any) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 <= value < OPTION_COUNT
    )


def grade_quiz(quiz: Quiz, answers: Sequence[Any]) -> QuizResult:
    """Grade user answers locally against quiz.questions and return QuizResult."""
    total = len(quiz.questions)
    if len(answers) != total:
        raise QuizSubmissionError(
            f"Expected {total} answers, received {len(answers)}."
        )

    unanswered = [idx for idx, ans in enumerate(answers, start=1) if ans is None]
    if unanswered:
        missing_str = ", ".join(str(n) for n in unanswered)
        raise QuizSubmissionError(
            f"Please answer all questions before submitting (missing: {missing_str}).",
            unanswered=unanswered,
        )

    question_results: list[QuestionResult] = []
    correct_count = 0

    for number, (question, ans) in enumerate(zip(quiz.questions, answers), start=1):
        if not _is_valid_index(ans):
            raise QuizSubmissionError(
                f"Invalid answer index for question {number}: {ans!r}."
            )
        is_correct = ans == question.correct_answer
        if is_correct:
            correct_count += 1
        question_results.append(
            QuestionResult(
                number=number,
                question=question.question,
                options=tuple(question.options),
                selected_answer=ans,
                correct_answer=question.correct_answer,
                is_correct=is_correct,
                explanation=question.explanation,
            )
        )

    percentage = round((correct_count / total) * 100.0, 1)
    return QuizResult(
        lesson_number=quiz.lesson_number,
        correct_count=correct_count,
        total_questions=total,
        percentage=percentage,
        question_results=tuple(question_results),
    )
