"""Validated local saved-course file format (JSON schema v1)."""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    field_validator,
    model_validator,
)

from classbuild.models.course import CourseOutline, Difficulty, NonEmptyStr
from classbuild.models.lesson import LessonContent
from classbuild.models.quiz import Quiz

SCHEMA_VERSION = 1
APP_NAME = "Mini ClassBuild"
COURSE_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def new_course_id() -> str:
    """Return a random 32-hex-character storage ID, never derived from the course title."""
    return uuid.uuid4().hex


class SourceDocument(BaseModel):
    """Metadata of the PDF a saved course's grounded lessons were created from (never content)."""

    model_config = ConfigDict(extra="forbid")

    filename: NonEmptyStr
    fingerprint: NonEmptyStr


class SavedCourse(BaseModel):
    """Complete, validated saved-course payload. Never stores API keys, chats, quiz answers, PDFs, or embeddings."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = SCHEMA_VERSION
    app: Literal["Mini ClassBuild"] = APP_NAME
    course_id: str
    created_at: datetime
    updated_at: datetime
    topic: NonEmptyStr
    difficulty: Difficulty
    outline: CourseOutline
    lessons: list[LessonContent] = Field(default_factory=list)
    quizzes: list[Quiz] = Field(default_factory=list)
    source_document: SourceDocument | None = None
    selected_lesson: StrictInt | None = Field(default=None, ge=1)

    @field_validator("course_id")
    @classmethod
    def valid_course_id(cls, value: str) -> str:
        if not isinstance(value, str) or not COURSE_ID_PATTERN.fullmatch(value):
            raise ValueError("course_id must be a 32-character lowercase hexadecimal string.")
        return value

    @model_validator(mode="after")
    def check_consistency(self) -> SavedCourse:
        if self.difficulty != self.outline.difficulty:
            raise ValueError(
                f"Saved difficulty '{self.difficulty}' does not match outline difficulty '{self.outline.difficulty}'."
            )
        if self.updated_at < self.created_at:
            raise ValueError("updated_at cannot be earlier than created_at.")

        outline_by_num = {lesson.lesson_number: lesson for lesson in self.outline.lessons}

        if self.selected_lesson is not None and self.selected_lesson not in outline_by_num:
            raise ValueError(
                f"selected_lesson {self.selected_lesson} does not exist in the course outline."
            )

        lessons_seen: dict[int, LessonContent] = {}
        for lesson in self.lessons:
            num = lesson.lesson_number
            if num in lessons_seen:
                raise ValueError(f"Duplicate saved lesson for lesson_number {num}.")
            if num not in outline_by_num:
                raise ValueError(f"Saved lesson {num} does not exist in the course outline.")
            expected_title = outline_by_num[num].title
            if _normalize(lesson.title) != _normalize(expected_title):
                raise ValueError(
                    f"Saved lesson {num} title '{lesson.title}' does not match outline title '{expected_title}'."
                )
            lessons_seen[num] = lesson

        quizzes_seen: set[int] = set()
        for quiz in self.quizzes:
            num = quiz.lesson_number
            if num in quizzes_seen:
                raise ValueError(f"Duplicate saved quiz for lesson_number {num}.")
            if num not in lessons_seen:
                raise ValueError(
                    f"Saved quiz for lesson {num} requires lesson {num} to be saved as well."
                )
            expected_title = outline_by_num[num].title
            if _normalize(quiz.lesson_title) != _normalize(expected_title):
                raise ValueError(
                    f"Saved quiz {num} title '{quiz.lesson_title}' does not match outline title '{expected_title}'."
                )
            quizzes_seen.add(num)

        grounded_lessons = [lesson for lesson in self.lessons if lesson.grounding is not None]
        if grounded_lessons:
            if self.source_document is None:
                raise ValueError(
                    "source_document is required when the course contains grounded lessons."
                )
            for lesson in grounded_lessons:
                assert lesson.grounding is not None
                if lesson.grounding.document_fingerprint != self.source_document.fingerprint:
                    raise ValueError(
                        f"Grounded lesson {lesson.lesson_number} fingerprint does not match source_document."
                    )

        return self

    def lessons_by_number(self) -> dict[int, LessonContent]:
        """Return saved lessons keyed by lesson_number for session state."""
        return {lesson.lesson_number: lesson for lesson in self.lessons}

    def quizzes_by_number(self) -> dict[int, Quiz]:
        """Return saved quizzes keyed by lesson_number for session state."""
        return {quiz.lesson_number: quiz for quiz in self.quizzes}

    def content_hash(self) -> str:
        """Return a SHA-256 hash of course content excluding timestamps so unsaved changes can be detected."""
        data = self.model_dump(mode="json", exclude={"created_at", "updated_at"})
        canonical = json.dumps(data, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()


def build_saved_course(
    *,
    course_id: str,
    topic: str,
    outline: CourseOutline,
    lessons: Mapping[int, LessonContent],
    quizzes: Mapping[int, Quiz],
    created_at: datetime | None = None,
    selected_lesson: int | None = None,
) -> SavedCourse:
    """Build a validated SavedCourse from session-state objects, deriving source_document from grounded lessons."""
    now = datetime.now(timezone.utc)
    created = created_at or now
    updated = now if now >= created else created

    ordered_lessons = [lessons[num] for num in sorted(lessons.keys())]
    ordered_quizzes = [quizzes[num] for num in sorted(quizzes.keys())]

    source_doc: SourceDocument | None = None
    for lesson in ordered_lessons:
        if lesson.grounding is not None:
            candidate = SourceDocument(
                filename=lesson.grounding.source_filename,
                fingerprint=lesson.grounding.document_fingerprint,
            )
            if source_doc is None:
                source_doc = candidate
            elif source_doc.fingerprint != candidate.fingerprint:
                raise ValueError(
                    "Grounded lessons in the same course must come from the same PDF document."
                )

    return SavedCourse(
        schema_version=SCHEMA_VERSION,
        app=APP_NAME,
        course_id=course_id,
        created_at=created,
        updated_at=updated,
        topic=topic.strip() or outline.title,
        difficulty=outline.difficulty,
        outline=outline,
        lessons=ordered_lessons,
        quizzes=ordered_quizzes,
        source_document=source_doc,
        selected_lesson=selected_lesson,
    )
