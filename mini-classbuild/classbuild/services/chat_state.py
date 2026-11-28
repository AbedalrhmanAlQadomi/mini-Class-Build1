"""Per-course, per-lesson, per-mode chat history management."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, MutableMapping
from typing import NamedTuple

from classbuild.models.chat import ChatMessage
from classbuild.models.lesson import LessonContent


class ChatThreadKey(NamedTuple):
    """Unique identifier for a lesson chat thread."""

    course_id: str
    lesson_number: int
    lesson_fingerprint: str
    document_fingerprint: str | None

    @property
    def is_pdf(self) -> bool:
        return self.document_fingerprint is not None


def lesson_fingerprint(content: LessonContent) -> str:
    """Return the first 16 hex characters of a SHA-256 hash of the lesson content."""
    payload = json.dumps(
        content.model_dump(mode="json"), sort_keys=True, ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def thread_key(
    course_id: str,
    content: LessonContent,
    document_fingerprint: str | None = None,
) -> ChatThreadKey:
    """Build a ChatThreadKey for the given course, lesson content, and optional PDF."""
    return ChatThreadKey(
        course_id=course_id,
        lesson_number=content.lesson_number,
        lesson_fingerprint=lesson_fingerprint(content),
        document_fingerprint=document_fingerprint,
    )


def get_history(
    chats: Mapping[ChatThreadKey, list[ChatMessage]],
    key: ChatThreadKey,
) -> list[ChatMessage]:
    """Return a shallow copy of the message list for key, oldest first."""
    return list(chats.get(key, ()))


def append_exchange(
    chats: MutableMapping[ChatThreadKey, list[ChatMessage]],
    key: ChatThreadKey,
    question: ChatMessage,
    answer: ChatMessage,
) -> None:
    """Append a complete user-question and assistant-answer pair together."""
    if question.role != "user":
        raise ValueError("question must have role='user'.")
    if answer.role != "assistant":
        raise ValueError("answer must have role='assistant'.")
    thread = chats.setdefault(key, [])
    thread.extend([question, answer])


def clear_thread(
    chats: MutableMapping[ChatThreadKey, list[ChatMessage]],
    key: ChatThreadKey,
) -> None:
    """Delete only the specified chat thread."""
    chats.pop(key, None)


def valid_thread_keys(
    course_id: str,
    lessons: Mapping[int, LessonContent],
    document_fingerprint: str | None,
) -> set[ChatThreadKey]:
    """Compute all thread keys that remain valid for the current course, lessons, and PDF."""
    valid: set[ChatThreadKey] = set()
    for content in lessons.values():
        valid.add(thread_key(course_id, content, document_fingerprint=None))
        if document_fingerprint is not None:
            valid.add(
                thread_key(
                    course_id, content, document_fingerprint=document_fingerprint
                )
            )
    return valid


def prune_chats(
    chats: MutableMapping[ChatThreadKey, list[ChatMessage]],
    valid_keys: set[ChatThreadKey],
) -> int:
    """Remove any chat thread not in valid_keys; return number of pruned threads."""
    stale = [key for key in list(chats.keys()) if key not in valid_keys]
    for key in stale:
        chats.pop(key, None)
    return len(stale)
