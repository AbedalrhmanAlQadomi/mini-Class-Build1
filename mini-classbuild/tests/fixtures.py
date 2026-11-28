"""Reusable valid test fixtures matching Groq structured JSON responses."""

from __future__ import annotations

import copy
from typing import Any

QUIZ_CORRECT_ANSWERS = [0, 1, 2, 3, 1]


def copy_of(data: Any) -> Any:
    """Return a deep copy so mutations never leak between tests."""
    return copy.deepcopy(data)


def valid_outline(
    lesson_count: int = 3,
    difficulty: str = "Beginner",
) -> dict[str, Any]:
    """Return a valid CourseOutline dictionary with lesson_count sequential lessons."""
    lessons = [
        {
            "lesson_number": idx,
            "title": f"Lesson {idx} title",
            "description": f"Overview of core concepts covered in lesson {idx}.",
            "learning_objectives": [
                f"Understand the main concept of lesson {idx}",
                f"Apply lesson {idx} skills in a small example",
            ],
        }
        for idx in range(1, lesson_count + 1)
    ]
    return {
        "title": "Introduction to Python",
        "description": "A practical starter course covering Python fundamentals.",
        "difficulty": difficulty,
        "learning_objectives": [
            "Write and run clean Python scripts",
            "Work with core Python data types and structures",
            "Build reusable functions to solve everyday problems",
        ],
        "lessons": lessons,
    }


def valid_lesson(
    lesson_number: int = 1,
    title: str = "Lesson 1 title",
    sections: int = 3,
) -> dict[str, Any]:
    """Return a valid ordinary LessonContent dictionary."""
    sec_list = [
        {
            "heading": f"Concept {idx}",
            "explanation": f"Clear explanation for concept {idx} in {title}.",
            "example": f"value_{idx} = {idx} * 10\nprint(value_{idx})",
        }
        for idx in range(1, sections + 1)
    ]
    return {
        "lesson_number": lesson_number,
        "title": title,
        "introduction": f"Welcome to {title}. In this lesson you will learn key building blocks.",
        "sections": sec_list,
        "summary": f"You reviewed the core ideas of {title} with hands-on examples.",
        "exercises": [
            {
                "question": f"Write a short snippet demonstrating concept 1 from {title}.",
                "hint": "Start by assigning a variable and printing its value.",
            },
            {
                "question": f"Modify the example in {title} to handle a second input.",
                "hint": "Use a descriptive variable name for the second value.",
            },
        ],
    }


def valid_quiz(
    lesson_number: int = 1,
    lesson_title: str = "Lesson 1 title",
) -> dict[str, Any]:
    """Return a valid 5-question Quiz dictionary with QUIZ_CORRECT_ANSWERS."""
    questions = []
    for idx, correct_idx in enumerate(QUIZ_CORRECT_ANSWERS, start=1):
        questions.append(
            {
                "question": f"Question {idx}: Which statement accurately describes topic {idx}?",
                "options": [
                    f"Option A for question {idx}",
                    f"Option B for question {idx}",
                    f"Option C for question {idx}",
                    f"Option D for question {idx}",
                ],
                "correct_answer": correct_idx,
                "explanation": f"Option {correct_idx + 1} matches what was taught in {lesson_title}.",
            }
        )
    return {
        "lesson_number": lesson_number,
        "lesson_title": lesson_title,
        "questions": questions,
    }
