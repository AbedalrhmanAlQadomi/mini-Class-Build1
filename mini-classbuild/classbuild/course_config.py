"""Course configuration form options and input validation."""

from __future__ import annotations

from dataclasses import dataclass

DIFFICULTY_LEVELS = ("Beginner", "Intermediate", "Advanced")
DEFAULT_DIFFICULTY = "Beginner"
MIN_LESSONS = 2
MAX_LESSONS = 5
DEFAULT_LESSONS = 3


@dataclass(frozen=True)
class CourseConfig:
    """Validated course generation settings."""

    topic: str
    difficulty: str
    lesson_count: int

    def to_dict(self) -> dict[str, str | int]:
        """Return settings as a plain dictionary for session state."""
        return {
            "topic": self.topic,
            "difficulty": self.difficulty,
            "lesson_count": self.lesson_count,
        }


class CourseConfigError(ValueError):
    """Raised when user-supplied course settings fail validation."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


def validate_course_config(
    topic: object,
    difficulty: object,
    lesson_count: object,
) -> CourseConfig:
    """Validate topic, difficulty, and lesson count before calling Groq."""
    errors: list[str] = []

    cleaned_topic = topic.strip() if isinstance(topic, str) else ""
    if not cleaned_topic:
        errors.append("Course topic must not be empty.")

    if not isinstance(difficulty, str) or difficulty not in DIFFICULTY_LEVELS:
        allowed = ", ".join(DIFFICULTY_LEVELS)
        errors.append(f"Difficulty must be one of: {allowed}.")

    valid_count = (
        isinstance(lesson_count, int)
        and not isinstance(lesson_count, bool)
        and MIN_LESSONS <= lesson_count <= MAX_LESSONS
    )
    if not valid_count:
        errors.append(
            f"Lesson count must be an integer between {MIN_LESSONS} and {MAX_LESSONS}."
        )

    if errors:
        raise CourseConfigError(errors)

    assert isinstance(difficulty, str)
    assert isinstance(lesson_count, int)
    return CourseConfig(
        topic=cleaned_topic,
        difficulty=difficulty,
        lesson_count=lesson_count,
    )
