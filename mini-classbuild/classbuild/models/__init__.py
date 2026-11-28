"""Public exports for Pydantic schemas and validators."""

from classbuild.models.chat import CITATION_MARKER, ChatMessage
from classbuild.models.course import (
    CourseOutline,
    Difficulty,
    LessonOutline,
    NonEmptyStr,
    validate_outline,
)
from classbuild.models.lesson import (
    Exercise,
    LessonContent,
    LessonGrounding,
    LessonSection,
    SourceReference,
    validate_lesson,
)
from classbuild.models.quiz import (
    OPTION_COUNT,
    QUESTION_COUNT,
    Question,
    Quiz,
    validate_quiz,
)

__all__ = [
    "CITATION_MARKER",
    "ChatMessage",
    "CourseOutline",
    "Difficulty",
    "Exercise",
    "LessonContent",
    "LessonGrounding",
    "LessonOutline",
    "LessonSection",
    "NonEmptyStr",
    "OPTION_COUNT",
    "QUESTION_COUNT",
    "Question",
    "Quiz",
    "SourceReference",
    "validate_lesson",
    "validate_outline",
    "validate_quiz",
]
