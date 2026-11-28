"""Unit tests for LessonChatService, chat_state, and ChatMessage."""

from __future__ import annotations

import unittest

from pydantic import ValidationError

from classbuild.llm import ChatText
from classbuild.models.chat import ChatMessage
from classbuild.models.lesson import validate_lesson
from classbuild.rag.embeddings import EmbeddingService
from classbuild.rag.pdf_processor import process_pdf
from classbuild.rag.retriever import build_index
from classbuild.services.chat_state import (
    append_exchange,
    clear_thread,
    get_history,
    prune_chats,
    thread_key,
    valid_thread_keys,
)
from classbuild.services.lesson_chat import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    MAX_HISTORY_TURNS,
    ChatAnswerError,
    ChatInputError,
    LessonChatContext,
    LessonChatService,
    readable_citations,
)
from tests.embedding_fakes import FakeEncoder
from tests.fixtures import valid_lesson
from tests.pdf_fixtures import make_pdf
from tests.test_course_generator import FakeClient
from tests.test_lesson_generator import make_outline


def _chat_ctx():
    outline = make_outline(3)
    content = validate_lesson(valid_lesson(1, "Variables and Data Types"))
    ctx = LessonChatContext.from_course(outline, "Python", 1, content)
    return outline, content, ctx


class LessonChatTests(unittest.TestCase):
    def test_lesson_mode_sends_context_and_bounded_history(self) -> None:
        _, _, ctx = _chat_ctx()
        history: list[ChatMessage] = []
        for i in range(MAX_HISTORY_TURNS + 3):
            history.append(ChatMessage(role="user", content=f"Q{i}", mode="lesson"))
            history.append(ChatMessage(role="assistant", content=f"A{i}", mode="lesson"))

        client = FakeClient(ChatText(text="Here is a simpler explanation.", finish_reason="length"))
        svc = LessonChatService(client=client)
        reply = svc.answer(ctx, "Explain this simpler", history=history)

        self.assertTrue(reply.answer.truncated)
        sent_messages = client.chat_calls[0]["messages"]
        self.assertEqual(sent_messages[0]["role"], "system")
        self.assertIn(ctx.lesson_content.introduction, sent_messages[0]["content"])
        # system + (MAX_HISTORY_TURNS * 2) + new user question
        self.assertEqual(len(sent_messages), 1 + MAX_HISTORY_TURNS * 2 + 1)

    def test_invalid_question_rejected_before_api_call(self) -> None:
        _, _, ctx = _chat_ctx()
        client = FakeClient()
        svc = LessonChatService(client=client)
        with self.assertRaises(ChatInputError):
            svc.answer(ctx, "   ")
        with self.assertRaises(ChatInputError):
            svc.answer(ctx, "a" * 1001)
        self.assertEqual(len(client.chat_calls), 0)
        self.assertEqual(len(client.calls), 0)

    def test_pdf_mode_returns_valid_citations(self) -> None:
        _, _, ctx = _chat_ctx()
        raw = make_pdf(["Lists are mutable and tuples are immutable in Python."])
        doc = process_pdf("python.pdf", raw)
        embed = EmbeddingService(model=FakeEncoder())
        idx = build_index(doc, embed)

        client = FakeClient(
            {
                "evidence_sufficient": True,
                "answer": "Lists are mutable while tuples are immutable [p1-c1].",
                "source_ids": ["p1-c1"],
            }
        )
        svc = LessonChatService(client=client, embedding_service=embed)
        reply = svc.answer(ctx, "Difference between lists and tuples?", document=doc, index=idx)
        self.assertEqual(reply.answer.status, "answered")
        self.assertEqual(reply.answer.cited_pages, [1])
        self.assertIn("[p. 1]", readable_citations(reply.answer.content, reply.answer.sources))

    def test_pdf_mode_insufficient_evidence_skips_groq(self) -> None:
        _, _, ctx = _chat_ctx()
        raw = make_pdf(["Python variables and lists."])
        doc = process_pdf("python.pdf", raw)
        embed = EmbeddingService(model=FakeEncoder())
        idx = build_index(doc, embed)

        client = FakeClient()
        svc = LessonChatService(client=client, embedding_service=embed)
        reply = svc.answer(ctx, "How do Kubernetes pods work?", document=doc, index=idx)
        self.assertEqual(reply.answer.status, "insufficient_evidence")
        self.assertEqual(reply.answer.content, INSUFFICIENT_EVIDENCE_MESSAGE)
        self.assertEqual(len(client.calls), 0)

    def test_pdf_mode_rejects_uncited_page_mentions(self) -> None:
        _, _, ctx = _chat_ctx()
        raw = make_pdf(["Lists are mutable and tuples are immutable in Python."])
        doc = process_pdf("python.pdf", raw)
        embed = EmbeddingService(model=FakeEncoder())
        idx = build_index(doc, embed)

        client = FakeClient(
            {
                "evidence_sufficient": True,
                "answer": "As shown on page 5, lists are mutable [p1-c1].",
                "source_ids": ["p1-c1"],
            }
        )
        svc = LessonChatService(client=client, embedding_service=embed)
        with self.assertRaises(ChatAnswerError):
            svc.answer(ctx, "lists and tuples", document=doc, index=idx)

    def test_chat_message_rules(self) -> None:
        with self.assertRaises(ValidationError):
            ChatMessage(
                role="assistant",
                content="Answer without sources",
                mode="pdf",
                status="answered",
                sources=[],
                document_fingerprint="abc123",
            )


class ChatStateTests(unittest.TestCase):
    def test_threads_isolated_and_pdf_pruned_on_change(self) -> None:
        l1 = validate_lesson(valid_lesson(1, "Variables and Data Types"))
        l2 = validate_lesson(valid_lesson(2, "Control Flow and Loops"))
        k1_lesson = thread_key("c1", l1, None)
        k1_pdf = thread_key("c1", l1, "fp_old")
        k2_lesson = thread_key("c1", l2, None)

        chats: dict = {}
        u = ChatMessage(role="user", content="Hi", mode="lesson")
        a = ChatMessage(role="assistant", content="Hello", mode="lesson")
        append_exchange(chats, k1_lesson, u, a)
        append_exchange(chats, k1_pdf, u, a)
        append_exchange(chats, k2_lesson, u, a)

        # Clear only lesson 2
        clear_thread(chats, k2_lesson)
        self.assertEqual(len(get_history(chats, k2_lesson)), 0)
        self.assertEqual(len(get_history(chats, k1_lesson)), 2)

        # Replace PDF fingerprint -> prunes old PDF thread but keeps lesson-mode thread
        valid = valid_thread_keys("c1", {1: l1, 2: l2}, "fp_new")
        pruned = prune_chats(chats, valid)
        self.assertEqual(pruned, 1)
        self.assertIn(k1_lesson, chats)
        self.assertNotIn(k1_pdf, chats)


if __name__ == "__main__":
    unittest.main()
