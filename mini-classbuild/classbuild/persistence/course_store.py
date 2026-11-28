"""Safe, atomic local JSON storage for saved courses (standard library + Pydantic only)."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from classbuild.persistence.saved_course import (
    COURSE_ID_PATTERN,
    SCHEMA_VERSION,
    SavedCourse,
)

DEFAULT_SAVE_DIR = Path("saved_courses")
SAVE_DIR_ENV = "MINICLASSBUILD_SAVE_DIR"
MAX_COURSE_FILE_BYTES = 2 * 1024 * 1024  # 2 MB


class CourseStorageError(Exception):
    """Base error for reading or writing local saved-course files."""


class InvalidCourseIdError(CourseStorageError):
    """Raised when a course_id fails the 32-hex-character safety check."""


class CourseNotFoundError(CourseStorageError):
    """Raised when no saved-course file exists for the given course_id."""


class CourseFileTooLargeError(CourseStorageError):
    """Raised when a course file exceeds MAX_COURSE_FILE_BYTES."""


class CorruptedCourseFileError(CourseStorageError):
    """Raised when a saved-course file has invalid JSON, schema errors, or a mismatched ID."""


class UnsupportedSchemaVersionError(CourseStorageError):
    """Raised when a saved-course file declares an unsupported schema_version."""


@dataclass(frozen=True)
class SavedCourseSummary:
    """One summary row shown in the Saved Courses panel."""

    course_id: str
    title: str
    topic: str
    difficulty: str
    total_lessons: int
    generated_lessons: int
    quiz_count: int
    is_pdf_based: bool
    source_filename: str | None
    updated_at: datetime


@dataclass(frozen=True)
class CourseListing:
    """Readable saved courses (newest first) plus a note for every damaged file."""

    courses: list[SavedCourseSummary]
    damaged: list[tuple[str, str]]


class CourseStore:
    """Reads and writes validated SavedCourse JSON files atomically in one folder."""

    def __init__(
        self,
        directory: str | Path | None = None,
        max_bytes: int = MAX_COURSE_FILE_BYTES,
    ) -> None:
        if directory is not None:
            resolved_dir = Path(directory)
        else:
            env_dir = os.getenv(SAVE_DIR_ENV, "").strip()
            resolved_dir = Path(env_dir) if env_dir else DEFAULT_SAVE_DIR
        self.directory = resolved_dir
        self.max_bytes = max_bytes

    def path_for(self, course_id: str) -> Path:
        """Build the safe file path course-<id>.json inside self.directory."""
        if not isinstance(course_id, str) or not COURSE_ID_PATTERN.fullmatch(course_id):
            raise InvalidCourseIdError(
                "Invalid course ID. Expected a 32-character hexadecimal identifier."
            )
        base = self.directory.resolve()
        candidate = (base / f"course-{course_id}.json").resolve()
        if candidate.parent != base:
            raise InvalidCourseIdError("Course path escapes the save directory.")
        return candidate

    def save(self, course: SavedCourse) -> Path:
        """Re-validate course, check size limit, and write atomically via os.replace()."""
        try:
            validated = SavedCourse.model_validate(course.model_dump(mode="python"))
        except ValidationError as exc:
            raise CorruptedCourseFileError(
                f"Cannot save invalid course data: {exc}"
            ) from exc

        target = self.path_for(validated.course_id)
        payload = json.dumps(
            validated.model_dump(mode="json"), indent=2, ensure_ascii=False
        ).encode("utf-8")
        if len(payload) > self.max_bytes:
            raise CourseFileTooLargeError(
                f"Course file exceeds the {self.max_bytes // (1024 * 1024)} MB size limit."
            )

        self.directory.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        try:
            fd, raw_tmp = tempfile.mkstemp(
                prefix=".tmp-course-", suffix=".json", dir=str(self.directory)
            )
            tmp_path = Path(raw_tmp)
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, target)
            tmp_path = None
        except OSError as exc:
            raise CourseStorageError(f"Could not write saved course file: {exc}") from exc
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

        return target

    def _load_file(self, path: Path, expected_course_id: str) -> SavedCourse:
        if not path.exists() or not path.is_file():
            raise CourseNotFoundError(f"Saved course '{expected_course_id}' was not found.")

        try:
            size = path.stat().st_size
        except OSError as exc:
            raise CourseStorageError(f"Could not inspect saved course file: {exc}") from exc

        if size > self.max_bytes:
            raise CourseFileTooLargeError(
                f"Saved course file '{path.name}' exceeds the maximum allowed size."
            )

        try:
            raw_text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise CorruptedCourseFileError(
                f"Saved course file '{path.name}' could not be read as UTF-8 text."
            ) from exc

        try:
            data: Any = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise CorruptedCourseFileError(
                f"Saved course file '{path.name}' contains invalid JSON: {exc.msg}."
            ) from exc

        if not isinstance(data, dict):
            raise CorruptedCourseFileError(
                f"Saved course file '{path.name}' must contain a JSON object."
            )

        version = data.get("schema_version")
        if version != SCHEMA_VERSION:
            raise UnsupportedSchemaVersionError(
                f"Saved course file '{path.name}' uses unsupported schema_version {version!r} "
                f"(expected {SCHEMA_VERSION})."
            )

        try:
            loaded = SavedCourse.model_validate(data)
        except ValidationError as exc:
            raise CorruptedCourseFileError(
                f"Saved course file '{path.name}' failed validation: {exc.errors()[0]['msg']}."
            ) from exc

        if loaded.course_id != expected_course_id:
            raise CorruptedCourseFileError(
                f"Saved course file '{path.name}' has mismatched course_id '{loaded.course_id}'."
            )

        return loaded

    def load(self, course_id: str) -> SavedCourse:
        """Load and fully validate a saved course by its course_id."""
        path = self.path_for(course_id)
        return self._load_file(path, course_id)

    def list_courses(self) -> CourseListing:
        """List summaries of all readable course-*.json files (newest first) and report damaged ones."""
        if not self.directory.exists():
            return CourseListing(courses=[], damaged=[])

        summaries: list[SavedCourseSummary] = []
        damaged: list[tuple[str, str]] = []

        for entry in sorted(self.directory.iterdir()):
            if not entry.is_file():
                continue
            name = entry.name
            if name.startswith(".") or not (name.startswith("course-") and name.endswith(".json")):
                continue
            stem_id = name[len("course-") : -len(".json")]
            if not COURSE_ID_PATTERN.fullmatch(stem_id):
                continue

            try:
                course = self._load_file(entry, stem_id)
            except CourseStorageError as exc:
                damaged.append((name, str(exc)))
                continue

            summaries.append(
                SavedCourseSummary(
                    course_id=course.course_id,
                    title=course.outline.title,
                    topic=course.topic,
                    difficulty=course.difficulty,
                    total_lessons=len(course.outline.lessons),
                    generated_lessons=len(course.lessons),
                    quiz_count=len(course.quizzes),
                    is_pdf_based=course.source_document is not None,
                    source_filename=(
                        course.source_document.filename
                        if course.source_document is not None
                        else None
                    ),
                    updated_at=course.updated_at,
                )
            )

        summaries.sort(key=lambda item: item.updated_at, reverse=True)
        return CourseListing(courses=summaries, damaged=damaged)
