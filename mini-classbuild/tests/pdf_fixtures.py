"""In-memory PDF builders for offline tests (no binary fixture files required)."""

from __future__ import annotations

import io
from collections.abc import Sequence

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject


def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _add_text_page(writer: PdfWriter, text: str | None) -> None:
    page = writer.add_blank_page(width=612, height=792)
    if text is None:
        return

    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font)
    resources = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
    )
    page[NameObject("/Resources")] = resources

    lines = text.splitlines() or [""]
    commands = ["BT", "/F1 12 Tf", "50 740 Td", "16 TL"]
    for idx, line in enumerate(lines):
        escaped = _escape_pdf_text(line)
        if idx == 0:
            commands.append(f"({escaped}) Tj")
        else:
            commands.append(f"T* ({escaped}) Tj")
    commands.append("ET")

    stream = DecodedStreamObject()
    stream.set_data("\n".join(commands).encode("latin-1", errors="replace"))
    stream_ref = writer._add_object(stream)
    page[NameObject("/Contents")] = stream_ref


def make_pdf(pages: Sequence[str | None]) -> bytes:
    """Create a valid PDF in memory; pass None for an image-only/empty page."""
    writer = PdfWriter()
    for page_text in pages:
        _add_text_page(writer, page_text)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def make_encrypted_pdf(
    pages: Sequence[str | None],
    user_password: str = "secret",
) -> bytes:
    """Create a password-protected PDF in memory."""
    writer = PdfWriter()
    for page_text in pages:
        _add_text_page(writer, page_text)
    writer.encrypt(user_password=user_password)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()
