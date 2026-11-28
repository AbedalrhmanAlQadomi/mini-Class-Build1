"""Helpers to identify and remove grounded lessons whose PDF is no longer loaded."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from typing import Any

from classbuild.models.lesson import LessonContent


def stale_grounded_lessons(
    lessons: Mapping[int, LessonContent],
    current_fingerprint: str | None,
) -> list[int]:
    """Return sorted lesson numbers of grounded lessons whose PDF fingerprint differs."""
    stale: list[int] = []
    for num, content in lessons.items():
        if content.grounding is not None:
            if current_fingerprint is None or content.grounding.document_fingerprint != current_fingerprint:
                stale.append(num)
    return sorted(stale)


def remove_stale_grounded_lessons(
    lessons: MutableMapping[int, LessonContent],
    current_fingerprint: str | None,
    *dependent: MutableMapping[int, Any],
) -> list[int]:
    """Remove stale grounded lessons and their dependent entries (quizzes, results, attempts)."""
    stale = stale_grounded_lessons(lessons, current_fingerprint)
    for num in stale:
        lessons.pop(num, None)
        for store in dependent:
            store.pop(num, None)
    return stale
