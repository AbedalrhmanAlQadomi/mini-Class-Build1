"""Pydantic v2 schema for lesson Q&A chat messages."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from classbuild.models.course import NonEmptyStr
from classbuild.models.lesson import SourceReference

CITATION_MARKER = re.compile(r"\[(p\d+-c\d+)\]")


class ChatMessage(BaseModel):
    """Immutable chat message with strict source/citation consistency checks."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    role: Literal["user", "assistant"]
    content: NonEmptyStr
    mode: Literal["lesson", "pdf"] = "lesson"
    status: Literal["answered", "insufficient_evidence"] = "answered"
    sources: list[SourceReference] = Field(default_factory=list)
    document_fingerprint: NonEmptyStr | None = None
    truncated: bool = False

    @property
    def cited_pages(self) -> list[int]:
        return sorted({src.page_number for src in self.sources})

    @model_validator(mode="after")
    def check_sources(self) -> ChatMessage:
        if self.role == "user":
            if self.sources:
                raise ValueError("User messages cannot include sources.")
            if self.status != "answered":
                raise ValueError("User messages must have status 'answered'.")
            if self.truncated:
                raise ValueError("User messages cannot be marked truncated.")
            return self

        if self.mode == "lesson":
            if self.sources:
                raise ValueError("Lesson-mode assistant messages cannot include PDF sources.")
            if self.status != "answered":
                raise ValueError("Lesson-mode assistant messages must have status 'answered'.")
            if self.document_fingerprint is not None:
                raise ValueError(
                    "Lesson-mode assistant messages cannot carry a document_fingerprint."
                )
            return self

        # PDF-mode assistant message
        if self.document_fingerprint is None:
            raise ValueError("PDF-mode assistant answers must record document_fingerprint.")

        if self.status == "insufficient_evidence":
            if self.sources:
                raise ValueError("An insufficient-evidence reply must not cite sources.")
            markers = CITATION_MARKER.findall(self.content)
            if markers:
                raise ValueError("An insufficient-evidence reply must not contain citation markers.")
            return self

        if not self.sources:
            raise ValueError("An answered PDF-mode reply must cite at least one source.")

        seen_ids: set[str] = set()
        for src in self.sources:
            if src.chunk_id in seen_ids:
                raise ValueError(f"Duplicate source '{src.chunk_id}' in chat message.")
            seen_ids.add(src.chunk_id)

        inline_markers = CITATION_MARKER.findall(self.content)
        unknown = [m for m in inline_markers if m not in seen_ids]
        if unknown:
            raise ValueError(
                f"Inline citation markers not present in message sources: {sorted(set(unknown))}."
            )
        return self
