"""Unit tests for CourseOutline Pydantic schema in classbuild/models/course.py."""

from __future__ import annotations

import unittest

from pydantic import ValidationError

from classbuild.models.course import validate_outline
from tests.fixtures import copy_of, valid_outline


class ValidOutlineTests(unittest.TestCase):
    def test_valid_outline_passes(self) -> None:
        outline = validate_outline(
            valid_outline(3, "Beginner"),
            expected_lesson_count=3,
            expected_difficulty="Beginner",
        )
        self.assertEqual([lesson.lesson_number for lesson in outline.lessons], [1, 2, 3])
        self.assertEqual(outline.difficulty, "Beginner")

    def test_whitespace_is_stripped(self) -> None:
        data = valid_outline(2)
        data["title"] = "  Python Basics  "
        data["lessons"][0]["title"] = "  Variables and Types  "
        outline = validate_outline(data)
        self.assertEqual(outline.title, "Python Basics")
        self.assertEqual(outline.lessons[0].title, "Variables and Types")


class RejectedOutlineTests(unittest.TestCase):
    def test_missing_course_field(self) -> None:
        for field in ("title", "description", "difficulty", "learning_objectives", "lessons"):
            with self.subTest(field=field):
                data = valid_outline(3)
                del data[field]
                with self.assertRaises(ValidationError):
                    validate_outline(data)

    def test_missing_lesson_field(self) -> None:
        for field in ("lesson_number", "title", "description", "learning_objectives"):
            with self.subTest(field=field):
                data = valid_outline(3)
                del data["lessons"][0][field]
                with self.assertRaises(ValidationError):
                    validate_outline(data)

    def test_empty_strings(self) -> None:
        data = valid_outline(3)
        data["title"] = "   "
        with self.assertRaises(ValidationError):
            validate_outline(data)

        data2 = valid_outline(3)
        data2["learning_objectives"][0] = ""
        with self.assertRaises(ValidationError):
            validate_outline(data2)

    def test_invalid_difficulty(self) -> None:
        for bad in ("Expert", "beginner", "", 123):
            with self.subTest(bad=bad):
                data = valid_outline(3)
                data["difficulty"] = bad
                with self.assertRaises(ValidationError):
                    validate_outline(data)

    def test_difficulty_must_match_request(self) -> None:
        data = valid_outline(3, difficulty="Advanced")
        with self.assertRaises(ValidationError):
            validate_outline(data, expected_difficulty="Beginner")

    def test_wrong_lesson_count(self) -> None:
        for count in (2, 4):
            with self.subTest(count=count):
                data = valid_outline(count)
                with self.assertRaises(ValidationError):
                    validate_outline(data, expected_lesson_count=3)

    def test_no_lessons(self) -> None:
        data = valid_outline(2)
        data["lessons"] = []
        with self.assertRaises(ValidationError):
            validate_outline(data)

    def test_nonsequential_lesson_numbers(self) -> None:
        for numbers in ([1, 3, 4], [0, 1, 2], [2, 1, 3], [1, 1, 2]):
            with self.subTest(numbers=numbers):
                data = valid_outline(3)
                for lesson, num in zip(data["lessons"], numbers):
                    lesson["lesson_number"] = num
                with self.assertRaises(ValidationError):
                    validate_outline(data)

    def test_objective_counts(self) -> None:
        data_few = valid_outline(3)
        data_few["learning_objectives"] = ["Only one", "Only two"]
        with self.assertRaises(ValidationError):
            validate_outline(data_few)

        data_many = valid_outline(3)
        data_many["learning_objectives"] = [f"Obj {i}" for i in range(6)]
        with self.assertRaises(ValidationError):
            validate_outline(data_many)

        data_lesson_few = valid_outline(3)
        data_lesson_few["lessons"][0]["learning_objectives"] = ["Just one"]
        with self.assertRaises(ValidationError):
            validate_outline(data_lesson_few)

    def test_wrong_types(self) -> None:
        data = valid_outline(3)
        data["lessons"][0]["lesson_number"] = "1"
        with self.assertRaises(ValidationError):
            validate_outline(data)

        data2 = valid_outline(3)
        data2["learning_objectives"] = "Not a list"
        with self.assertRaises(ValidationError):
            validate_outline(data2)

    def test_extra_fields_rejected(self) -> None:
        data = valid_outline(3)
        data["unexpected_key"] = "nope"
        with self.assertRaises(ValidationError):
            validate_outline(data)

    def test_original_data_not_modified(self) -> None:
        data = valid_outline(2)
        data["title"] = "  Keep Raw  "
        snapshot = copy_of(data)
        validate_outline(data)
        self.assertEqual(data, snapshot)


if __name__ == "__main__":
    unittest.main()
