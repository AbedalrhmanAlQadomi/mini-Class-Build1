"""Pure-Python Markdown exporter for Mini ClassBuild courses (no Groq, no Streamlit)."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from classbuild.models.course import CourseOutline
from classbuild.models.lesson import LessonContent
from classbuild.models.quiz import Quiz

OPTION_LETTERS = "ABCD"


def _one_line(text: str) -> str:
    """Collapse whitespace and newlines into a single space for Markdown list items."""
    return " ".join(text.split())


def _sources_line(lesson: LessonContent, source_ids: Sequence[str]) -> str:
    """Format a grounded section's citation line using verified page numbers."""
    if not source_ids or lesson.grounding is None:
        return ""
    by_id = {src.chunk_id: src for src in lesson.grounding.sources}
    parts: list[str] = []
    for cid in source_ids:
        src = by_id.get(cid)
        if src is not None:
            parts.append(f"{src.chunk_id} (p. {src.page_number})")
    if not parts:
        return ""
    return "*Sources: " + ", ".join(parts) + "*"


def course_filename(title: str) -> str:
    """Create a safe lowercase .md download filename from a course title."""
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    if not slug:
        slug = "course"
    return f"{slug[:80]}.md"


def course_to_markdown(
    outline: CourseOutline,
    topic: str,
    lessons: Mapping[int, LessonContent],
    quizzes: Mapping[int, Quiz],
) -> str:
    """Render a course outline, generated lessons, sources, quizzes, and a separate Answer Key as Markdown."""
    lines: list[str] = []

    lines.append(f"# {outline.title}")
    lines.append("")
    lines.append(f"- **Topic:** {_one_line(topic or outline.title)}")
    lines.append(f"- **Difficulty:** {outline.difficulty}")
    lines.append(f"- **Lessons:** {len(outline.lessons)}")
    lines.append("")
    lines.append(outline.description)
    lines.append("")

    lines.append("## Course Learning Objectives")
    lines.append("")
    for obj in outline.learning_objectives:
        lines.append(f"- {_one_line(obj)}")
    lines.append("")

    lines.append("## Course Outline")
    lines.append("")
    for item in outline.lessons:
        status = "Generated" if item.lesson_number in lessons else "Not generated yet"
        lines.append(
            f"{item.lesson_number}. **{item.title}** ({status}) — {_one_line(item.description)}"
        )
    lines.append("")

    answer_key_blocks: list[str] = []

    for item in outline.lessons:
        num = item.lesson_number
        lines.append(f"## Lesson {num}: {item.title}")
        lines.append("")
        lines.append("**Lesson Objectives:**")
        lines.append("")
        for obj in item.learning_objectives:
            lines.append(f"- {_one_line(obj)}")
        lines.append("")

        content = lessons.get(num)
        if content is None:
            lines.append("*This lesson has not been generated yet.*")
            lines.append("")
            continue

        lines.append("### Introduction")
        lines.append("")
        lines.append(content.introduction)
        lines.append("")

        for sec in content.sections:
            lines.append(f"### {sec.heading}")
            lines.append("")
            lines.append(sec.explanation)
            lines.append("")
            lines.append("**Example:**")
            lines.append("")
            lines.append(sec.example)
            lines.append("")
            src_line = _sources_line(content, sec.source_ids)
            if src_line:
                lines.append(src_line)
                lines.append("")

        lines.append("### Summary")
        lines.append("")
        lines.append(content.summary)
        lines.append("")

        lines.append("### Exercises")
        lines.append("")
        for idx, ex in enumerate(content.exercises, start=1):
            lines.append(f"{idx}. **Task:** {_one_line(ex.question)}")
            lines.append(f"   - *Hint:* {_one_line(ex.hint)}")
        lines.append("")

        if content.grounding is not None:
            lines.append("### Sources")
            lines.append("")
            lines.append(
                f"Reference PDF: `{content.grounding.source_filename}` "
                f"(Cited pages: {', '.join(str(p) for p in content.cited_pages)})"
            )
            lines.append("")
            for src in content.grounding.sources:
                lines.append(
                    f"- **{src.chunk_id}** — {src.source_filename}, Page {src.page_number} "
                    f"(similarity {src.similarity:.2f})"
                )
            lines.append("")

        quiz = quizzes.get(num)
        if quiz is not None:
            lines.append(f"### Quiz — Lesson {num}")
            lines.append("")
            key_lines = [f"### Lesson {num}: {quiz.lesson_title}", ""]
            for q_idx, question in enumerate(quiz.questions, start=1):
                lines.append(f"{q_idx}. {_one_line(question.question)}")
                for opt_idx, opt in enumerate(question.options):
                    letter = OPTION_LETTERS[opt_idx]
                    lines.append(f"   - **{letter}.** {_one_line(opt)}")
                lines.append("")

                correct_letter = OPTION_LETTERS[question.correct_answer]
                correct_text = _one_line(question.options[question.correct_answer])
                key_lines.append(
                    f"{q_idx}. **{correct_letter}** ({correct_text}) — {_one_line(question.explanation)}"
                )
            key_lines.append("")
            answer_key_blocks.append("\n".join(key_lines))

    if answer_key_blocks:
        lines.append("## Answer Key")
        lines.append("")
        lines.extend(answer_key_blocks)

    return "\n".join(lines).rstrip() + "\n"
