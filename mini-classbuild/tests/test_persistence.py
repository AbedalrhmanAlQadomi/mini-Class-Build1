"""Unit tests for SavedCourse, CourseStore, and pure-Python Markdown export."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from classbuild.export import course_filename, course_to_markdown
from classbuild.models.course import validate_outline
from classbuild.models.lesson import validate_lesson
from classbuild.models.quiz import validate_quiz
from classbuild.persistence import (
    CorruptedCourseFileError,
    CourseFileTooLargeError,
    CourseNotFoundError,
    CourseStore,
    InvalidCourseIdError,
    UnsupportedSchemaVersionError,
    build_saved_course,
    new_course_id,
)
from tests.fixtures import valid_lesson, valid_outline, valid_quiz


def _sample_course(course_id: str | None = None, *, grounded: bool = False):
    cid = course_id or new_course_id()
    outline = validate_outline(valid_outline(3, "Beginner"))
    l1_data = valid_lesson(1, "Lesson 1 title")
    if grounded:
        l1_data["sections"][0]["source_ids"] = ["p1-c1"]
        l1_data["grounding"] = {
            "document_fingerprint": "a" * 64,
            "source_filename": "python.pdf",
            "retrieval_query": "Lesson 1 title",
            "sources": [
                {
                    "chunk_id": "p1-c1",
                    "source_filename": "python.pdf",
                    "page_number": 1,
                    "chunk_index": 0,
                    "similarity": 0.88,
                    "text": "Python is dynamically typed.",
                }
            ],
        }
    l1 = validate_lesson(l1_data, expected_lesson_number=1, expected_title="Lesson 1 title")
    q1 = validate_quiz(valid_quiz(1, "Lesson 1 title"), expected_lesson_number=1, expected_title="Lesson 1 title")
    return build_saved_course(
        course_id=cid,
        topic="Introduction to Python",
        outline=outline,
        lessons={1: l1},
        quizzes={1: q1},
        selected_lesson=1,
    )


class CourseStoreTests(unittest.TestCase):
    def test_save_load_update_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = CourseStore(tmp)
            course = _sample_course(grounded=True)
            path = store.save(course)
            self.assertTrue(path.exists())

            loaded = store.load(course.course_id)
            self.assertEqual(loaded.outline, course.outline)
            self.assertEqual(loaded.lessons_by_number(), course.lessons_by_number())
            self.assertEqual(loaded.quizzes_by_number(), course.quizzes_by_number())
            self.assertEqual(loaded.source_document, course.source_document)
            self.assertEqual(loaded.content_hash(), course.content_hash())

            # Update with a second lesson
            l2 = validate_lesson(valid_lesson(2, "Lesson 2 title"))
            updated = build_saved_course(
                course_id=course.course_id,
                topic=course.topic,
                outline=course.outline,
                lessons={1: course.lessons[0], 2: l2},
                quizzes=course.quizzes_by_number(),
                created_at=course.created_at,
                selected_lesson=2,
            )
            self.assertNotEqual(updated.content_hash(), course.content_hash())
            store.save(updated)

            listing = store.list_courses()
            self.assertEqual(len(listing.courses), 1)
            self.assertEqual(listing.courses[0].generated_lessons, 2)
            self.assertTrue(listing.courses[0].is_pdf_based)

    def test_safety_checks_damaged_traversal_version_size(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = CourseStore(tmp, max_bytes=4096)

            # Path traversal rejected
            with self.assertRaises(InvalidCourseIdError):
                store.path_for("../../secret")
            with self.assertRaises(InvalidCourseIdError):
                store.load("not-a-32-hex-id")

            # Missing course
            with self.assertRaises(CourseNotFoundError):
                store.load("0" * 32)

            # Damaged JSON
            bad_id = "1" * 32
            (Path(tmp) / f"course-{bad_id}.json").write_text("{broken", encoding="utf-8")
            with self.assertRaises(CorruptedCourseFileError):
                store.load(bad_id)

            # Unsupported schema version
            ver_id = "2" * 32
            (Path(tmp) / f"course-{ver_id}.json").write_text(
                json.dumps({"schema_version": 99}), encoding="utf-8"
            )
            with self.assertRaises(UnsupportedSchemaVersionError):
                store.load(ver_id)

            # Mismatched course_id inside valid JSON
            course = _sample_course()
            wrong_name_id = "3" * 32
            (Path(tmp) / f"course-{wrong_name_id}.json").write_text(
                json.dumps(course.model_dump(mode="json")), encoding="utf-8"
            )
            with self.assertRaises(CorruptedCourseFileError):
                store.load(wrong_name_id)

            # Size limit exceeded on write and read
            tiny_store = CourseStore(tmp, max_bytes=100)
            with self.assertRaises(CourseFileTooLargeError):
                tiny_store.save(course)

            # Temporary and unrelated files ignored by list_courses()
            (Path(tmp) / ".tmp-course-abc.json").write_text("partial", encoding="utf-8")
            (Path(tmp) / "notes.txt").write_text("unrelated", encoding="utf-8")
            listing = store.list_courses()
            self.assertEqual(len(listing.courses), 0)
            self.assertEqual(len(listing.damaged), 3)

    def test_no_secrets_chats_answers_or_vectors_saved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = CourseStore(tmp)
            course = _sample_course(grounded=True)
            path = store.save(course)
            raw_text = path.read_text(encoding="utf-8")
            data = json.loads(raw_text)
            for forbidden in ("api_key", "groq_api_key", "chats", "quiz_results", "embeddings", "pdf_bytes"):
                self.assertNotIn(forbidden, data)
            self.assertNotIn("gsk_", raw_text)


class MarkdownExportTests(unittest.TestCase):
    def test_full_markdown_export_and_answer_key(self) -> None:
        course = _sample_course(grounded=True)
        md = course_to_markdown(
            course.outline,
            course.topic,
            course.lessons_by_number(),
            course.quizzes_by_number(),
        )
        self.assertIn("# Introduction to Python", md)
        self.assertIn("## Lesson 1: Lesson 1 title", md)
        self.assertIn("p1-c1 (p. 1)", md)
        self.assertIn("## Lesson 2: Lesson 2 title", md)
        self.assertIn("not been generated yet", md.lower())
        self.assertIn("### Quiz — Lesson 1", md)
        self.assertIn("## Answer Key", md)
        # Answer Key must come after the Quiz section
        self.assertGreater(md.index("## Answer Key"), md.index("### Quiz — Lesson 1"))

        # Without quizzes, Answer Key is omitted
        md_no_quiz = course_to_markdown(
            course.outline, course.topic, course.lessons_by_number(), {}
        )
        self.assertNotIn("## Answer Key", md_no_quiz)

    def test_safe_filename_generation(self) -> None:
        self.assertEqual(
            course_filename("Introduction to Python! (2026)"),
            "introduction-to-python-2026.md",
        )
        self.assertEqual(course_filename("!!!"), "course.md")


if __name__ == "__main__":
    unittest.main()
