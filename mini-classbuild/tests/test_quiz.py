"""Unit tests for Quiz schema, local quiz grader, and QuizGenerator service."""

from __future__ import annotations

import unittest

from pydantic import ValidationError

from classbuild.llm import AuthenticationError, RateLimitError
from classbuild.models.lesson import LessonContent, validate_lesson
from classbuild.models.quiz import Quiz, validate_quiz
from classbuild.services.lesson_generator import LessonSelectionError
from classbuild.services.quiz_generator import (
    SYSTEM_PROMPT,
    QuizGenerator,
    QuizPrerequisiteError,
    QuizValidationError,
    quiz_json_schema,
)
from classbuild.services.quiz_grader import QuizSubmissionError, grade_quiz
from classbuild.services.structured_output import StructuredGenerationError
from tests.fixtures import QUIZ_CORRECT_ANSWERS, valid_lesson, valid_quiz
from tests.test_course_generator import FakeClient, json_failure
from tests.test_lesson_generator import make_outline


def lesson2_content() -> LessonContent:
    return validate_lesson(
        valid_lesson(2, "Control Flow and Loops"),
        expected_lesson_number=2,
        expected_title="Control Flow and Loops",
    )


def make_quiz(
    lesson_number: int = 2,
    lesson_title: str = "Control Flow and Loops",
) -> Quiz:
    return validate_quiz(
        valid_quiz(lesson_number, lesson_title),
        expected_lesson_number=lesson_number,
        expected_title=lesson_title,
    )


class QuizModelTests(unittest.TestCase):
    def test_valid_quiz_passes(self) -> None:
        quiz = make_quiz()
        self.assertEqual(len(quiz.questions), 5)
        self.assertTrue(all(len(q.options) == 4 for q in quiz.questions))

    def test_four_or_six_questions_rejected(self) -> None:
        q4 = valid_quiz()
        q4["questions"] = q4["questions"][:4]
        with self.assertRaises(ValidationError):
            validate_quiz(q4)

        q6 = valid_quiz()
        extra = dict(q6["questions"][0])
        extra["question"] = "Sixth unique question?"
        q6["questions"].append(extra)
        with self.assertRaises(ValidationError):
            validate_quiz(q6)

    def test_wrong_option_count_rejected(self) -> None:
        q3 = valid_quiz()
        q3["questions"][0]["options"] = ["A", "B", "C"]
        with self.assertRaises(ValidationError):
            validate_quiz(q3)

        q5 = valid_quiz()
        q5["questions"][0]["options"] = ["A", "B", "C", "D", "E"]
        with self.assertRaises(ValidationError):
            validate_quiz(q5)

    def test_invalid_correct_answer_rejected(self) -> None:
        for bad in (-1, 4, 10, "2", 1.5, True, None):
            with self.subTest(bad=bad):
                data = valid_quiz()
                data["questions"][0]["correct_answer"] = bad
                with self.assertRaises(ValidationError):
                    validate_quiz(data)

    def test_duplicate_options_rejected(self) -> None:
        data = valid_quiz()
        data["questions"][0]["options"] = ["Yes", "yes ", "No", "Maybe"]
        with self.assertRaises(ValidationError):
            validate_quiz(data)

    def test_empty_text_rejected(self) -> None:
        data = valid_quiz()
        data["questions"][0]["explanation"] = "   "
        with self.assertRaises(ValidationError):
            validate_quiz(data)

    def test_missing_fields_rejected(self) -> None:
        data = valid_quiz()
        del data["questions"][0]["explanation"]
        with self.assertRaises(ValidationError):
            validate_quiz(data)

    def test_duplicate_questions_rejected(self) -> None:
        data = valid_quiz()
        data["questions"][1]["question"] = data["questions"][0]["question"].upper()
        with self.assertRaises(ValidationError):
            validate_quiz(data)

    def test_wrong_lesson_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            validate_quiz(valid_quiz(1, "Wrong Lesson"), expected_lesson_number=2)


class GradingTests(unittest.TestCase):
    def test_all_correct_is_100(self) -> None:
        res = grade_quiz(make_quiz(), QUIZ_CORRECT_ANSWERS)
        self.assertEqual(res.correct_count, 5)
        self.assertEqual(res.percentage, 100.0)

    def test_three_correct_is_60(self) -> None:
        answers = list(QUIZ_CORRECT_ANSWERS)
        answers[0] = (answers[0] + 1) % 4
        answers[4] = (answers[4] + 1) % 4
        res = grade_quiz(make_quiz(), answers)
        self.assertEqual(res.correct_count, 3)
        self.assertEqual(res.percentage, 60.0)
        self.assertFalse(res.question_results[0].is_correct)
        self.assertFalse(res.question_results[4].is_correct)
        self.assertTrue(res.question_results[1].is_correct)

    def test_zero_correct_is_0(self) -> None:
        wrong = [(idx + 1) % 4 for idx in QUIZ_CORRECT_ANSWERS]
        res = grade_quiz(make_quiz(), wrong)
        self.assertEqual(res.correct_count, 0)
        self.assertEqual(res.percentage, 0.0)

    def test_question_level_feedback(self) -> None:
        quiz = make_quiz()
        res = grade_quiz(quiz, QUIZ_CORRECT_ANSWERS)
        first = res.question_results[0]
        self.assertEqual(first.selected_text, quiz.questions[0].options[QUIZ_CORRECT_ANSWERS[0]])
        self.assertEqual(first.correct_text, quiz.questions[0].options[QUIZ_CORRECT_ANSWERS[0]])
        self.assertEqual(first.explanation, quiz.questions[0].explanation)

    def test_incomplete_submission_rejected(self) -> None:
        answers = [0, None, 2, None, 1]
        with self.assertRaises(QuizSubmissionError) as ctx:
            grade_quiz(make_quiz(), answers)
        self.assertEqual(ctx.exception.unanswered, [2, 4])
        self.assertIn("missing: 2, 4", str(ctx.exception))

    def test_invalid_answer_indices_rejected(self) -> None:
        for bad in (-1, 4, "1", True, 1.0):
            with self.subTest(bad=bad):
                answers = list(QUIZ_CORRECT_ANSWERS)
                answers[2] = bad
                with self.assertRaises(QuizSubmissionError):
                    grade_quiz(make_quiz(), answers)


class QuizGeneratorTests(unittest.TestCase):
    def test_generates_quiz_from_lesson_content(self) -> None:
        outline = make_outline(3)
        content = lesson2_content()
        client = FakeClient(valid_quiz(2, "Control Flow and Loops"))
        quiz = QuizGenerator(client).generate_quiz(outline, 2, content)
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(quiz.lesson_number, 2)

    def test_prompt_uses_full_lesson_content(self) -> None:
        outline = make_outline(3)
        content = lesson2_content()
        client = FakeClient(valid_quiz(2, "Control Flow and Loops"))
        QuizGenerator(client).generate_quiz(outline, 2, content)
        prompt = client.calls[0]["prompt"]
        self.assertIn(content.introduction, prompt)
        self.assertIn(content.sections[0].heading, prompt)
        self.assertIn(content.summary, prompt)

    def test_prompt_rules(self) -> None:
        self.assertIn("5", SYSTEM_PROMPT)
        self.assertIn("4", SYSTEM_PROMPT)
        self.assertIn("explanation", SYSTEM_PROMPT.lower())

    def test_schema_pins_lesson_and_answer_range(self) -> None:
        outline = make_outline(3)
        schema = quiz_json_schema(outline.lessons[1])
        self.assertEqual(schema["properties"]["lesson_number"]["enum"], [2])
        self.assertEqual(schema["properties"]["lesson_title"]["enum"], ["Control Flow and Loops"])
        self.assertEqual(
            schema["$defs"]["Question"]["properties"]["correct_answer"]["enum"],
            [0, 1, 2, 3],
        )

    def test_prerequisites_checked_before_api_call(self) -> None:
        outline = make_outline(3)
        client = FakeClient()
        with self.assertRaises(LessonSelectionError):
            QuizGenerator(client).generate_quiz(None, 2, lesson2_content())
        with self.assertRaises(QuizPrerequisiteError):
            QuizGenerator(client).generate_quiz(outline, 2, None)
        wrong_lesson = validate_lesson(valid_lesson(1, "Variables and Data Types"))
        with self.assertRaises(QuizPrerequisiteError):
            QuizGenerator(client).generate_quiz(outline, 2, wrong_lesson)
        self.assertEqual(len(client.calls), 0)

    def test_invalid_quiz_from_model_rejected(self) -> None:
        outline = make_outline(3)
        bad = valid_quiz(2, "Control Flow and Loops")
        bad["questions"][0]["options"] = ["Same", "same", "Other", "Another"]
        client = FakeClient(bad)
        with self.assertRaises(QuizValidationError):
            QuizGenerator(client).generate_quiz(outline, 2, lesson2_content())

    def test_structured_failure_retried_once(self) -> None:
        outline = make_outline(3)
        client = FakeClient(json_failure(), json_failure())
        with self.assertRaises(StructuredGenerationError):
            QuizGenerator(client).generate_quiz(outline, 2, lesson2_content())
        self.assertEqual(len(client.calls), 2)

    def test_auth_and_rate_limit_not_retried(self) -> None:
        outline = make_outline(3)
        for err in (AuthenticationError("401"), RateLimitError("429")):
            with self.subTest(err=type(err).__name__):
                client = FakeClient(err)
                with self.assertRaises(type(err)):
                    QuizGenerator(client).generate_quiz(outline, 2, lesson2_content())
                self.assertEqual(len(client.calls), 1)


if __name__ == "__main__":
    unittest.main()
