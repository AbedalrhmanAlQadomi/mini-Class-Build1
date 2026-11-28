"""Pydantic v2 models for processed PDF documents and page-aware chunks."""

from __future__ import annotations

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    computed_field,
    model_validator,
)

from classbuild.models.course import NonEmptyStr


class PageText(BaseModel):
    """Extracted and cleaned text for a single PDF page."""

    model_config = ConfigDict(extra="forbid")

    page_number: StrictInt = Field(ge=1)
    text: str = ""


class DocumentChunk(BaseModel):
    """A single page-bounded passage extracted from a PDF."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: NonEmptyStr
    source_filename: NonEmptyStr
    page_number: StrictInt = Field(ge=1)
    chunk_index: StrictInt = Field(ge=0)
    text: NonEmptyStr

    @property
    def char_count(self) -> int:
        return len(self.text)


class ProcessedDocument(BaseModel):
    """Validated representation of an uploaded PDF and its searchable chunks."""

    model_config = ConfigDict(extra="forbid")

    filename: NonEmptyStr
    fingerprint: NonEmptyStr
    page_count: StrictInt = Field(ge=1)
    extracted_pages: StrictInt = Field(ge=0)
    empty_pages: list[StrictInt] = Field(default_factory=list)
    word_count: StrictInt = Field(ge=0)
    char_count: StrictInt = Field(ge=0)
    chunk_size: StrictInt = Field(ge=1)
    chunk_overlap: StrictInt = Field(ge=0)
    chunks: list[DocumentChunk] = Field(min_length=1)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def chunk_count(self) -> int:
        return len(self.chunks)

    @model_validator(mode="after")
    def check_consistency(self) -> ProcessedDocument:
        if self.extracted_pages + len(self.empty_pages) != self.page_count:
            raise ValueError(
                "extracted_pages plus empty_pages count must equal page_count."
            )
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")
        seen: set[str] = set()
        for chunk in self.chunks:
            if chunk.chunk_id in seen:
                raise ValueError(f"Duplicate chunk_id '{chunk.chunk_id}' in document.")
            if chunk.page_number > self.page_count:
                raise ValueError(
                    f"Chunk '{chunk.chunk_id}' references page {chunk.page_number} > page_count {self.page_count}."
                )
            seen.add(chunk.chunk_id)
        return self

    def get_chunk(self, chunk_id: str) -> DocumentChunk | None:
        """Look up a chunk by its chunk_id, or return None."""
        for chunk in self.chunks:
            if chunk.chunk_id == chunk_id:
                return chunk
        return None
