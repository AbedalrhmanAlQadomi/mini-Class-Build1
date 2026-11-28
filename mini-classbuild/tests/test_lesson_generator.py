"""Unit tests for LessonContent schema and LessonGenerator service."""

from __future__ import annotations

import unittest

from pydantic import ValidationError

from classbuild.llm import AuthenticationError, RateLimitError
from classbuild.models.course import CourseOutline, validate_outline
from classbuild.models.lesson import validate_lesson
from classbuild.services.lesson_generator import (
    MAX_COMPLETION_TOKENS,
    SCHEMA_NAME,
    LessonGenerator,
    LessonSelectionError,
    LessonValidationError,
    lesson_json_schema,
)
from classbuild.services.structured_output import StructuredGenerationError
from tests.fixtures import valid_lesson, valid_outline
from tests.test_course_generator import FakeClient, json_failure


def make_outline(lessons: int = 3, difficulty: str = "Beginner") -> CourseOutline:
    titles = [
        "Variables and Data Types",
        "Control Flow and Loops",
        "Functions and Scope",
        "Working with Lists and Tuples",
        "Error Handling Basics",
    ]
    data = valid_outline(lessons, difficulty)
    for idx, item in enumerate(data["lessons"]):
        item["title"] = titles[idx]
    return validate_outline(data)


class LessonModelTests(unittest.TestCase):
    def test_valid_lesson_passes(self) -> None:
        for count in (2, 3, 4):
            with self.subTest(sections=count):
                lesson = validate_lesson(
                    valid_lesson(1, "Variables and Data Types", sections=count),
                    expected_lesson_number=1,
                    expected_title="Variables and Data Types",
                )
                self.assertEqual(len(lesson.sections), count)

    def test_missing_fields_rejected(self) -> None:
        data = valid_lesson()
        del data["summary"]
        with self.assertRaises(ValidationError):
            validate_lesson(data)

        data2 = valid_lesson()
        del data2["sections"][0]["example"]
        with self.assertRaises(ValidationError):
            validate_lesson(data2)

        data3 = valid_lesson()
        del data3["exercises"][0]["hint"]
        with self.assertRaises(ValidationError):
            validate_lesson(data3)

    def test_empty_text_rejected(self) -> None:
        data = valid_lesson()
        data["sections"][0]["example"] = "   "
        with self.assertRaises(ValidationError):
            validate_lesson(data)

    def test_section_and_exercise_counts(self) -> None:
        for bad_sec in (1, 5):
            with self.subTest(sections=bad_sec):
                with self.assertRaises(ValidationError):
                    validate_lesson(valid_lesson(sections=bad_sec))

        data_ex1 = valid_lesson()
        data_ex1["exercises"] = data_ex1["exercises"][:1]
        with self.assertRaises(ValidationError):
            validate_lesson(data_ex1)

        data_ex3 = valid_lesson()
        data_ex3["exercises"].append({"question": "Extra", "hint": "Hint"})
        with self.assertRaises(ValidationError):
            validate_lesson(data_ex3)

    def test_wrong_lesson_number_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            validate_lesson(valid_lesson(3, "Lesson 2"), expected_lesson_number=2)

    def test_wrong_title_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            validate_lesson(valid_lesson(1, "Other Title"), expected_title="Variables")

    def test_title_match_ignores_case_and_spacing(self) -> None:
        lesson = validate_lesson(
            valid_lesson(1, "  variables   AND  data types "),
            expected_lesson_number=1,
            expected_title="Variables and Data Types",
        )
        self.assertEqual(lesson.lesson_number, 1)

    def test_extra_fields_rejected(self) -> None:
        data = valid_lesson()
        data["quiz"] = []
        with self.assertRaises(ValidationError):
            validate_lesson(data)


class LessonGeneratorTests(unittest.TestCase):
    def test_generates_selected_lesson(self) -> None:
        outline = make_outline(3)
        client = FakeClient(valid_lesson(2, "Control Flow and Loops"))
        lesson = LessonGenerator(client).generate_lesson(outline, 2)
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(lesson.lesson_number, 2)
        self.assertEqual(lesson.title, "Control Flow and Loops")

    def test_prompt_contains_course_context(self) -> None:
        outline = make_outline(3)
        client = FakeClient(valid_lesson(2, "Control Flow and Loops"))
        LessonGenerator(client).generate_lesson(outline, 2)
        prompt = client.calls[0]["prompt"]
        self.assertIn(outline.title, prompt)
        self.assertIn("Variables and Data Types", prompt)
        self.assertIn("Functions and Scope", prompt)

    def test_request_settings(self) -> None:
        outline = make_outline(3)
        client = FakeClient(valid_lesson(2, "Control Flow and Loops"))
        LessonGenerator(client).generate_lesson(outline, 2)
        call = client.calls[0]
        self.assertEqual(call["max_completion_tokens"], MAX_COMPLETION_TOKENS)
        self.assertEqual(call["schema_name"], SCHEMA_NAME)

    def test_schema_pins_selected_lesson(self) -> None:
        outline = make_outline(3)
        schema = lesson_json_schema(outline.lessons[1])
        self.assertEqual(schema["properties"]["lesson_number"]["enum"], [2])
        self.assertEqual(schema["properties"]["title"]["enum"], ["Control Flow and Loops"])
        self.assertNotIn("grounding", schema["properties"])

    def test_missing_outline(self) -> None:
        client = FakeClient()
        with self.assertRaises(LessonSelectionError):
            LessonGenerator(client).generate_lesson(None, 1)
        self.assertEqual(len(client.calls), 0)

    def test_invalid_lesson_selection(self) -> None:
        outline = make_outline(3)
        for bad_num in (0, 4, 99):
            with self.subTest(bad_num=bad_num):
                client = FakeClient()
                with self.assertRaises(LessonSelectionError):
                    LessonGenerator(client).generate_lesson(outline, bad_num)
                self.assertEqual(len(client.calls), 0)

    def test_wrong_number_or_title_from_model_rejected(self) -> None:
        outline = make_outline(3)
        client = FakeClient(valid_lesson(1, "Variables and Data Types"))
        with self.assertRaises(LessonValidationError):
            LessonGenerator(client).generate_lesson(outline, 2)

    def test_invalid_content_not_retried(self) -> None:
        outline = make_outline(3)
        bad = valid_lesson(2, "Control Flow and Loops", sections=1)
        client = FakeClient(bad)
        with self.assertRaises(LessonValidationError):
            LessonGenerator(client).generate_lesson(outline, 2)
        self.assertEqual(len(client.calls), 1)

    def test_structured_failure_retried_once_then_succeeds(self) -> None:
        outline = make_outline(3)
        client = FakeClient(json_failure(), valid_lesson(2, "Control Flow and Loops"))
        lesson = LessonGenerator(client).generate_lesson(outline, 2)
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(lesson.lesson_number, 2)

    def test_structured_failure_twice(self) -> None:
        outline = make_outline(3)
        client = FakeClient(json_failure(), json_failure())
        with self.assertRaises(StructuredGenerationError):
            LessonGenerator(client).generate_lesson(outline, 2)
        self.assertEqual(len(client.calls), 2)

    def test_auth_and_rate_limit_not_retried(self) -> None:
        outline = make_outline(3)
        for err in (AuthenticationError("401"), RateLimitError("429")):
            with self.subTest(err=type(err).__name__):
                client = FakeClient(err)
                with self.assertRaises(type(err)):
                    LessonGenerator(client).generate_lesson(outline, 2)
                self.assertEqual(len(client.calls), 1)


if __name__ == "__main__":
    unittest.main()
