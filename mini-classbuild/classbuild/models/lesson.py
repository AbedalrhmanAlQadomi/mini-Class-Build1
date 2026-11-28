"""Pydantic v2 schemas for full lesson content and PDF grounding citations."""

from __future__ import annotations

from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    ValidationInfo,
    field_validator,
    model_validator,
)

from classbuild.models.course import NonEmptyStr


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


class LessonSection(BaseModel):
    """One teaching section inside a lesson."""

    model_config = ConfigDict(extra="forbid")

    heading: NonEmptyStr
    explanation: NonEmptyStr
    example: NonEmptyStr
    source_ids: list[NonEmptyStr] = Field(default_factory=list)

    @field_validator("source_ids")
    @classmethod
    def no_duplicate_ids(cls, value: list[str]) -> list[str]:
        seen: set[str] = set()
        for item in value:
            if item in seen:
                raise ValueError(f"Duplicate source_id '{item}' in section.")
            seen.add(item)
        return value


class Exercise(BaseModel):
    """Practical exercise with a hint."""

    model_config = ConfigDict(extra="forbid")

    question: NonEmptyStr
    hint: NonEmptyStr


class SourceReference(BaseModel):
    """A cited passage copied from retrieval results, never invented by the AI."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: NonEmptyStr
    source_filename: NonEmptyStr
    page_number: StrictInt = Field(ge=1)
    chunk_index: StrictInt = Field(ge=0)
    similarity: float
    text: NonEmptyStr


class LessonGrounding(BaseModel):
    """Grounding metadata linking a lesson to passages from one PDF."""

    model_config = ConfigDict(extra="forbid")

    document_fingerprint: NonEmptyStr
    source_filename: NonEmptyStr
    retrieval_query: NonEmptyStr
    sources: list[SourceReference] = Field(min_length=1)


class LessonContent(BaseModel):
    """Full structured content for a single lesson."""

    model_config = ConfigDict(extra="forbid")

    lesson_number: StrictInt = Field(ge=1)
    title: NonEmptyStr
    introduction: NonEmptyStr
    sections: list[LessonSection] = Field(min_length=2, max_length=4)
    summary: NonEmptyStr
    exercises: list[Exercise] = Field(min_length=2, max_length=2)
    grounding: LessonGrounding | None = None

    @property
    def is_grounded(self) -> bool:
        return self.grounding is not None

    @property
    def cited_pages(self) -> list[int]:
        if self.grounding is None:
            return []
        return sorted({src.page_number for src in self.grounding.sources})

    @model_validator(mode="after")
    def check_matches_selected_lesson(self, info: ValidationInfo) -> LessonContent:
        context = info.context or {}
        expected_number = context.get("expected_lesson_number")
        if expected_number is not None and self.lesson_number != expected_number:
            raise ValueError(
                f"Expected lesson_number {expected_number}, got {self.lesson_number}."
            )
        expected_title = context.get("expected_title")
        if expected_title is not None and _normalize(self.title) != _normalize(expected_title):
            raise ValueError(
                f"Expected lesson title '{expected_title}', got '{self.title}'."
            )
        return self

    @model_validator(mode="after")
    def check_citations(self, info: ValidationInfo) -> LessonContent:
        cited_ids: set[str] = set()
        for section in self.sections:
            cited_ids.update(section.source_ids)

        if self.grounding is None:
            if cited_ids:
                raise ValueError("Ordinary lessons must not contain source_ids citations.")
            return self

        source_map: dict[str, SourceReference] = {}
        for src in self.grounding.sources:
            if src.chunk_id in source_map:
                raise ValueError(f"Duplicate source '{src.chunk_id}' in grounding.sources.")
            source_map[src.chunk_id] = src

        if not cited_ids:
            raise ValueError("A grounded lesson must cite at least one source_id in its sections.")

        missing = cited_ids - set(source_map.keys())
        if missing:
            raise ValueError(
                f"Cited source_ids missing from grounding.sources: {sorted(missing)}."
            )

        uncited = set(source_map.keys()) - cited_ids
        if uncited:
            raise ValueError(
                f"Sources listed in grounding.sources are not cited by any section: {sorted(uncited)}."
            )

        context = info.context or {}
        expected_fp = context.get("expected_fingerprint")
        if expected_fp is not None and self.grounding.document_fingerprint != expected_fp:
            raise ValueError(
                "Grounding document_fingerprint does not match the currently loaded PDF."
            )

        allowed_sources = context.get("allowed_sources")
        if allowed_sources is not None:
            for cid, src in source_map.items():
                if cid not in allowed_sources:
                    raise ValueError(f"Cited source '{cid}' was not among the retrieved passages.")
                expected_src = allowed_sources[cid]
                if not isinstance(expected_src, SourceReference):
                    expected_src = SourceReference.model_validate(expected_src)
                if src != expected_src:
                    raise ValueError(
                        f"Source '{cid}' does not match the retrieved passage metadata or text."
                    )
        return self


def validate_lesson(
    data: Any,
    expected_lesson_number: int | None = None,
    expected_title: str | None = None,
    allowed_sources: dict[str, SourceReference] | None = None,
    expected_fingerprint: str | None = None,
) -> LessonContent:
    """Validate decoded lesson JSON against LessonContent, selected lesson, and grounding."""
    context: dict[str, Any] = {}
    if expected_lesson_number is not None:
        context["expected_lesson_number"] = expected_lesson_number
    if expected_title is not None:
        context["expected_title"] = expected_title
    if allowed_sources is not None:
        context["allowed_sources"] = allowed_sources
    if expected_fingerprint is not None:
        context["expected_fingerprint"] = expected_fingerprint
    return LessonContent.model_validate(data, context=context)
