"""Offline end-to-end workflow test covering Stages 1–3 through real internal services."""

from __future__ import annotations

import json
import tempfile
import unittest
from typing import Any

from classbuild.course_config import validate_course_config
from classbuild.export import course_filename, course_to_markdown
from classbuild.llm import ChatText
from classbuild.persistence import CourseStore, build_saved_course, new_course_id
from classbuild.rag import EmbeddingService, build_index, process_pdf, search
from classbuild.services import (
    CourseGenerator,
    GroundedLessonGenerator,
    LessonChatContext,
    LessonChatService,
    LessonGenerator,
    QuizGenerator,
    append_exchange,
    get_history,
    grade_quiz,
    thread_key,
)
from scripts.run_evaluation import block_network
from tests.embedding_fakes import FakeEncoder
from tests.fixtures import QUIZ_CORRECT_ANSWERS, valid_lesson, valid_outline, valid_quiz
from tests.pdf_fixtures import make_pdf


class ScriptedGroq:
    """Deterministic fake Groq client keyed by schema_name and chat turn order."""

    def __init__(self, json_answers: dict[str, list[dict[str, Any]]], chat_answers: list[ChatText]) -> None:
        self._json = {k: list(v) for k, v in json_answers.items()}
        self._chat = list(chat_answers)
        self.json_calls: list[dict[str, Any]] = []
        self.chat_calls: list[dict[str, Any]] = []
        self.model = "openai/gpt-oss-20b"

    def generate_json(self, **kwargs: Any) -> dict[str, Any]:
        self.json_calls.append(kwargs)
        schema_name = kwargs["schema_name"]
        return self._json[schema_name].pop(0)

    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> ChatText:
        self.chat_calls.append({"messages": messages, **kwargs})
        return self._chat.pop(0)

    @property
    def total_requests(self) -> int:
        return len(self.json_calls) + len(self.chat_calls)

    @property
    def remaining_answers(self) -> int:
        return sum(len(v) for v in self._json.values()) + len(self._chat)


class EndToEndWorkflowTests(unittest.TestCase):
    def test_complete_offline_workflow(self) -> None:
        block_network()

        # Prepare realistic scripted answers
        outline_json = valid_outline(3, "Beginner")
        outline_json["lessons"][0]["title"] = "Variables and Dynamic Typing"
        outline_json["lessons"][1]["title"] = "Lists and Tuples"
        outline_json["lessons"][2]["title"] = "Functions in Python"

        lesson1_json = valid_lesson(1, "Variables and Dynamic Typing", sections=2)
        quiz1_json = valid_quiz(1, "Variables and Dynamic Typing")

        grounded_lesson2_draft = valid_lesson(2, "Lists and Tuples", sections=2)
        grounded_lesson2_draft["evidence_relevant"] = True
        grounded_lesson2_draft["sections"][0]["source_ids"] = ["p2-c1"]
        grounded_lesson2_draft["sections"][1]["source_ids"] = []

        scripted = ScriptedGroq(
            json_answers={
                "course_outline": [outline_json],
                "lesson_content": [lesson1_json],
                "lesson_quiz": [quiz1_json],
                "grounded_lesson_content": [grounded_lesson2_draft],
            },
            chat_answers=[
                ChatText(text="A list can be modified in place, whereas a tuple cannot.", finish_reason="stop"),
                ChatText(text="For example, my_list.append(4) works, while a tuple raises TypeError.", finish_reason="stop"),
            ],
        )
        embed_service = EmbeddingService(model=FakeEncoder())

        # 1. Course configuration
        cfg = validate_course_config("Introduction to Python", "Beginner", 3)

        # 2. Course outline
        outline = CourseGenerator(scripted).generate_outline(cfg)
        self.assertEqual(len(outline.lessons), 3)

        # 3. Ordinary lesson
        lesson1 = LessonGenerator(scripted).generate_lesson(outline, 1)
        self.assertFalse(lesson1.is_grounded)

        # 4. Quiz generation and local grading
        quiz1 = QuizGenerator(scripted).generate_quiz(outline, 1, lesson1)
        grade = grade_quiz(quiz1, QUIZ_CORRECT_ANSWERS)
        self.assertEqual(grade.correct_count, 5)
        self.assertEqual(grade.percentage, 100.0)

        # 5. PDF upload, chunking, indexing, and retrieval
        pdf_bytes = make_pdf(
            [
                "Python is dynamically typed so variables do not require type declarations.",
                "Lists are mutable sequences in Python, whereas tuples are immutable sequences.",
            ]
        )
        doc = process_pdf("intro_python.pdf", pdf_bytes)
        index = build_index(doc, embed_service)
        hits = search(index, doc, "difference between lists and tuples", embed_service, top_k=2)
        self.assertEqual(hits[0].page_number, 2)

        # 6. PDF-grounded lesson with verified citations
        lesson2 = GroundedLessonGenerator(
            client=scripted, embedding_service=embed_service
        ).generate_lesson(outline, 2, doc, index)
        self.assertTrue(lesson2.is_grounded)
        self.assertEqual(lesson2.cited_pages, [2])

        # 7. Lesson chat + follow-up receiving prior history
        ctx = LessonChatContext.from_course(outline, cfg.topic, 2, lesson2)
        chat_svc = LessonChatService(client=scripted, embedding_service=embed_service)
        chats: dict = {}
        key = thread_key("e2e-course", lesson2, None)

        r1 = chat_svc.answer(ctx, "Explain lists vs tuples simply.", history=get_history(chats, key))
        append_exchange(chats, key, r1.question, r1.answer)

        r2 = chat_svc.answer(ctx, "Give me a quick code example.", history=get_history(chats, key))
        append_exchange(chats, key, r2.question, r2.answer)
        self.assertEqual(len(get_history(chats, key)), 4)
        # Verify second chat request received the first exchange in its messages
        second_msgs = scripted.chat_calls[1]["messages"]
        self.assertTrue(any("Explain lists vs tuples simply." in m["content"] for m in second_msgs))

        # 8. Save to JSON (no secrets, chats, or vectors) and reload identically
        with tempfile.TemporaryDirectory() as tmp:
            store = CourseStore(tmp)
            cid = new_course_id()
            saved = build_saved_course(
                course_id=cid,
                topic=cfg.topic,
                outline=outline,
                lessons={1: lesson1, 2: lesson2},
                quizzes={1: quiz1},
                selected_lesson=2,
            )
            saved_path = store.save(saved)
            raw_json = json.loads(saved_path.read_text(encoding="utf-8"))
            for excluded in ("api_key", "chats", "quiz_results", "embeddings"):
                self.assertNotIn(excluded, raw_json)

            reloaded = store.load(cid)
            self.assertEqual(reloaded.outline, outline)
            self.assertEqual(reloaded.lessons_by_number(), {1: lesson1, 2: lesson2})
            self.assertEqual(reloaded.quizzes_by_number(), {1: quiz1})
            self.assertEqual(reloaded.source_document.fingerprint, doc.fingerprint)  # type: ignore[union-attr]

            # 9. Markdown export (no Groq call)
            md = course_to_markdown(
                reloaded.outline,
                reloaded.topic,
                reloaded.lessons_by_number(),
                reloaded.quizzes_by_number(),
            )
            self.assertEqual(course_filename(reloaded.outline.title), "introduction-to-python.md")
            self.assertIn("p2-c1 (p. 2)", md)
            self.assertIn("not been generated yet", md.lower())
            self.assertIn("## Answer Key", md)

        # 10. Exact expected Groq request count and zero leftover scripted answers
        self.assertEqual(scripted.total_requests, 6)
        self.assertEqual(scripted.remaining_answers, 0)


if __name__ == "__main__":
    unittest.main()
