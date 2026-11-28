"""Streamlit AppTest suite covering Stage 1, Stage 2, and Stage 3 UI behaviour."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from classbuild.llm import RateLimitError
from classbuild.models.course import validate_outline
from classbuild.models.lesson import validate_lesson
from classbuild.models.quiz import validate_quiz
from classbuild.persistence import (
    CourseStore,
    SAVE_DIR_ENV,
    build_saved_course,
    new_course_id,
)
from classbuild.rag import DOC_KEY, MaterialStatus, process_pdf
from classbuild.services.structured_output import StructuredGenerationError
from tests.fixtures import QUIZ_CORRECT_ANSWERS, valid_lesson, valid_outline, valid_quiz
from tests.pdf_fixtures import make_pdf


def fake_generate(self, config):
    data = valid_outline(config.lesson_count, config.difficulty)
    data["title"] = config.topic
    return validate_outline(
        data,
        expected_lesson_count=config.lesson_count,
        expected_difficulty=config.difficulty,
    )


def fake_lesson(self, outline, lesson_number):
    target = next(l for l in outline.lessons if l.lesson_number == lesson_number)
    return validate_lesson(
        valid_lesson(lesson_number, target.title),
        expected_lesson_number=lesson_number,
        expected_title=target.title,
    )


def fake_quiz(self, outline, lesson_number, content):
    target = next(l for l in outline.lessons if l.lesson_number == lesson_number)
    return validate_quiz(
        valid_quiz(lesson_number, target.title),
        expected_lesson_number=lesson_number,
        expected_title=target.title,
    )


def _find_text_input(at: AppTest, label: str):
    for widget in at.text_input:
        if widget.label == label:
            return widget
    raise AssertionError(f"Text input '{label}' not found.")


def _find_button(at: AppTest, label: str):
    for btn in at.button:
        if btn.label == label:
            return btn
    raise AssertionError(f"Button '{label}' not found.")


class AppTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._env_patch = patch.dict(os.environ, {SAVE_DIR_ENV: self._tmp.name})
        self._env_patch.start()

    def tearDown(self) -> None:
        self._env_patch.stop()
        self._tmp.cleanup()

    def _start(self) -> AppTest:
        at = AppTest.from_file("app.py", default_timeout=15)
        at.run()
        return at

    def _submit_topic(self, at: AppTest, topic: str) -> AppTest:
        _find_text_input(at, "Course Topic").set_value(topic)
        _find_button(at, "Generate Course").click().run()
        return at

    def test_invalid_topic_does_not_call_groq(self) -> None:
        with patch("classbuild.services.course_generator.CourseGenerator.generate_outline") as mock_gen:
            at = self._start()
            self._submit_topic(at, "   ")
            mock_gen.assert_not_called()
            self.assertTrue(any("empty" in w.value.lower() for w in at.warning))

    def test_valid_submit_generates_once_and_survives_reruns(self) -> None:
        with patch(
            "classbuild.services.course_generator.CourseGenerator.generate_outline",
            autospec=True,
            side_effect=fake_generate,
        ) as mock_gen:
            at = self._start()
            self._submit_topic(at, "Python Basics")
            self.assertEqual(mock_gen.call_count, 1)
            at.run()
            self.assertEqual(mock_gen.call_count, 1)
            self.assertEqual(at.session_state["course_outline"].title, "Python Basics")

    def test_failed_request_keeps_previous_course(self) -> None:
        with patch(
            "classbuild.services.course_generator.CourseGenerator.generate_outline",
            autospec=True,
            side_effect=[
                validate_outline(valid_outline(3, "Beginner")),
                RateLimitError("Rate limit exceeded"),
            ],
        ):
            at = self._start()
            self._submit_topic(at, "Python Basics")
            self.assertIsNotNone(at.session_state["course_outline"])

            # Second request fails: previous course must remain with a clear notice
            self._submit_topic(at, "Advanced Rust")
            self.assertEqual(at.session_state["course_outline"].title, "Introduction to Python")
            self.assertTrue(any("previous valid course" in i.value.lower() for i in at.info))

    def test_structured_generation_failure_shows_clear_error(self) -> None:
        with patch(
            "classbuild.services.course_generator.CourseGenerator.generate_outline",
            side_effect=StructuredGenerationError(
                "The AI couldn't produce a valid course outline after 2 attempts."
            ),
        ):
            at = self._start()
            self._submit_topic(at, "Python Basics")
            self.assertTrue(any("2 attempts" in e.value for e in at.error))


class QuizAppTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._env_patch = patch.dict(os.environ, {SAVE_DIR_ENV: self._tmp.name})
        self._env_patch.start()

    def tearDown(self) -> None:
        self._env_patch.stop()
        self._tmp.cleanup()

    def test_generate_and_grade_quiz_locally(self) -> None:
        with (
            patch(
                "classbuild.services.course_generator.CourseGenerator.generate_outline",
                autospec=True,
                side_effect=fake_generate,
            ),
            patch(
                "classbuild.services.lesson_generator.LessonGenerator.generate_lesson",
                autospec=True,
                side_effect=fake_lesson,
            ),
            patch(
                "classbuild.services.quiz_generator.QuizGenerator.generate_quiz",
                autospec=True,
                side_effect=fake_quiz,
            ),
        ):
            at = AppTest.from_file("app.py", default_timeout=15).run()
            _find_text_input(at, "Course Topic").set_value("Python Quiz Demo")
            _find_button(at, "Generate Course").click().run()
            _find_button(at, "Generate Lesson Content").click().run()
            _find_button(at, "Generate Quiz").click().run()

            self.assertIn(1, at.session_state["quizzes"])
            quiz_radios = [r for r in at.radio if r.label.startswith("Question ")]
            self.assertEqual(len(quiz_radios), 5)
            for radio, ans in zip(quiz_radios, QUIZ_CORRECT_ANSWERS):
                radio.set_value(ans)
            _find_button(at, "Submit Answers").click().run()

            self.assertIn(1, at.session_state["quiz_results"])
            self.assertEqual(at.session_state["quiz_results"][1].correct_count, 5)


class SaveLoadAppTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._env_patch = patch.dict(os.environ, {SAVE_DIR_ENV: self._tmp.name})
        self._env_patch.start()

    def tearDown(self) -> None:
        self._env_patch.stop()
        self._tmp.cleanup()

    def test_save_update_and_reload_without_groq(self) -> None:
        with (
            patch(
                "classbuild.services.course_generator.CourseGenerator.generate_outline",
                autospec=True,
                side_effect=fake_generate,
            ),
            patch(
                "classbuild.services.lesson_generator.LessonGenerator.generate_lesson",
                autospec=True,
                side_effect=fake_lesson,
            ),
        ):
            at = AppTest.from_file("app.py", default_timeout=15).run()
            _find_text_input(at, "Course Topic").set_value("Saved Python Course")
            _find_button(at, "Generate Course").click().run()
            _find_button(at, "Save Course").click().run()

            _find_button(at, "Generate Lesson Content").click().run()
            self.assertTrue(any("unsaved changes" in i.value.lower() for i in at.info))
            _find_button(at, "Update Saved Course").click().run()

        # New session: load without any Groq call
        with patch("classbuild.services.course_generator.CourseGenerator.generate_outline") as mock_gen:
            at2 = AppTest.from_file("app.py", default_timeout=15).run()
            _find_button(at2, "Load Selected Course").click().run()
            mock_gen.assert_not_called()
            self.assertEqual(at2.session_state["course_outline"].title, "Saved Python Course")
            self.assertIn(1, at2.session_state["lesson_contents"])

    def test_two_identical_titles_saved_separately(self) -> None:
        store = CourseStore(self._tmp.name)
        o1 = validate_outline(valid_outline(2, "Beginner"))
        store.save(
            build_saved_course(
                course_id=new_course_id(), topic="Python", outline=o1, lessons={}, quizzes={}
            )
        )
        store.save(
            build_saved_course(
                course_id=new_course_id(), topic="Python", outline=o1, lessons={}, quizzes={}
            )
        )
        self.assertEqual(len(store.list_courses().courses), 2)

    def test_loaded_pdf_course_blocks_unrelated_pdf(self) -> None:
        orig_pdf = process_pdf("python.pdf", make_pdf(["Python variables and lists."]))
        diff_pdf = process_pdf("python.pdf", make_pdf(["Completely different file with same name."]))

        outline = validate_outline(valid_outline(2, "Beginner"))
        l1_data = valid_lesson(1, "Lesson 1 title")
        l1_data["sections"][0]["source_ids"] = ["p1-c1"]
        l1_data["grounding"] = {
            "document_fingerprint": orig_pdf.fingerprint,
            "source_filename": orig_pdf.filename,
            "retrieval_query": "Lesson 1 title",
            "sources": [
                {
                    "chunk_id": "p1-c1",
                    "source_filename": orig_pdf.filename,
                    "page_number": 1,
                    "chunk_index": 0,
                    "similarity": 0.9,
                    "text": orig_pdf.chunks[0].text,
                }
            ],
        }
        l1 = validate_lesson(l1_data)
        saved = build_saved_course(
            course_id=new_course_id(),
            topic="Python",
            outline=outline,
            lessons={1: l1},
            quizzes={},
        )
        CourseStore(self._tmp.name).save(saved)

        at = AppTest.from_file("app.py", default_timeout=15).run()
        _find_button(at, "Load Selected Course").click().run()

        # Simulate an unrelated PDF with the exact same filename being loaded
        def fake_sync_diff(state, upload, processor=None):
            state[DOC_KEY] = diff_pdf
            return MaterialStatus(document=diff_pdf, error=None, processed_now=False)

        with patch("classbuild.rag.document_state.sync_learning_material", side_effect=fake_sync_diff):
            at.run()
            self.assertTrue(any("locked until you re-upload" in i.value.lower() for i in at.info))
            self.assertIn(1, at.session_state["lesson_contents"])

    def test_damaged_saved_files_reported_without_breaking_page(self) -> None:
        (Path(self._tmp.name) / f"course-{'a' * 32}.json").write_text("{damaged", encoding="utf-8")
        at = AppTest.from_file("app.py", default_timeout=15).run()
        self.assertTrue(any("skipped damaged" in w.value.lower() for w in at.warning))


if __name__ == "__main__":
    unittest.main()
