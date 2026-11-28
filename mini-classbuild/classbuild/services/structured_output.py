"""Shared structured JSON request helper, one-retry logic, and schema cleaner."""

from __future__ import annotations

import copy
import logging
from collections.abc import Sequence
from typing import Any

from pydantic import ValidationError

from classbuild.llm import InvalidJSONError, redact_secrets

MAX_ATTEMPTS = 2
LOG_PREVIEW_CHARS = 200

_UNSENT_KEYWORDS: frozenset[str] = frozenset(
    {
        "minItems",
        "maxItems",
        "minLength",
        "maxLength",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "title",
        "default",
        "pattern",
    }
)


class CourseGenerationError(Exception):
    """Base error for generation failures that are not raw Groq API errors."""


class ContentValidationError(CourseGenerationError):
    """Raised when JSON was syntactically valid but violated Pydantic rules."""

    def __init__(self, message: str, problems: list[str] | None = None) -> None:
        super().__init__(message)
        self.problems = list(problems or [])


class StructuredGenerationError(CourseGenerationError):
    """Raised when no usable JSON could be obtained even after the retry."""


def _clean_schema(node: Any) -> Any:
    """Recursively strip keywords Groq strict mode rejects without touching property names."""
    if isinstance(node, list):
        return [_clean_schema(item) for item in node]
    if not isinstance(node, dict):
        return node

    cleaned: dict[str, Any] = {}
    for key, value in node.items():
        if key in _UNSENT_KEYWORDS:
            continue
        if key == "properties" and isinstance(value, dict):
            # Never strip a property that happens to be named "title" (or any other keyword).
            cleaned["properties"] = {
                prop_name: _clean_schema(prop_schema)
                for prop_name, prop_schema in value.items()
            }
        elif key == "$defs" and isinstance(value, dict):
            cleaned["$defs"] = {
                def_name: _clean_schema(def_schema)
                for def_name, def_schema in value.items()
            }
        else:
            cleaned[key] = _clean_schema(value)

    if cleaned.get("type") == "object" and "properties" in cleaned:
        cleaned["additionalProperties"] = False
        cleaned["required"] = list(cleaned["properties"].keys())

    return cleaned


def strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Return a cleaned deep copy of a Pydantic JSON schema compatible with Groq strict mode."""
    return _clean_schema(copy.deepcopy(schema))


def describe_validation_error(exc: ValidationError) -> list[str]:
    """Convert a Pydantic ValidationError into concise human-readable lines."""
    lines: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ()))
        msg = err.get("msg", "Invalid value")
        lines.append(f"{loc}: {msg}" if loc else msg)
    return lines


def _log_structured_failure(
    logger: logging.Logger,
    model: str,
    attempt: int,
    exc: InvalidJSONError,
) -> None:
    raw = exc.failed_generation or ""
    preview = redact_secrets(raw[:LOG_PREVIEW_CHARS]).replace("\n", " ")
    if len(raw) > LOG_PREVIEW_CHARS:
        preview += "..."
    logger.warning(
        "Structured JSON failure | model=%s | attempt=%d/%d | category=%s | preview=%s",
        model,
        attempt,
        MAX_ATTEMPTS,
        exc.category,
        preview,
    )


def request_structured_json(
    client: Any,
    *,
    prompt: str,
    schema: dict[str, Any],
    schema_name: str,
    system_prompts: Sequence[str],
    max_completion_tokens: int,
    reasoning_effort: str,
    logger: logging.Logger,
    what: str,
    advice: str,
    history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Request structured JSON from client with at most one retry on InvalidJSONError."""
    if not system_prompts:
        raise ValueError("system_prompts must contain at least one prompt.")

    model_name = getattr(client, "model", "unknown")
    last_error: InvalidJSONError | None = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        sys_prompt = system_prompts[min(attempt - 1, len(system_prompts) - 1)]
        try:
            kwargs: dict[str, Any] = {
                "prompt": prompt,
                "schema": schema,
                "schema_name": schema_name,
                "system_prompt": sys_prompt,
                "max_completion_tokens": max_completion_tokens,
                "reasoning_effort": reasoning_effort,
            }
            if history is not None:
                kwargs["history"] = history
            return client.generate_json(**kwargs)
        except InvalidJSONError as exc:
            last_error = exc
            _log_structured_failure(logger, model_name, attempt, exc)
            if attempt >= MAX_ATTEMPTS:
                break

    reason = f" ({last_error.category})" if last_error is not None else ""
    raise StructuredGenerationError(
        f"The AI couldn't produce a valid {what} after {MAX_ATTEMPTS} attempts{reason}. {advice}"
    ) from last_error
