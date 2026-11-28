"""Wrapper around the official Groq SDK with bounded retries and secret redaction."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

import groq

from classbuild.config import MAX_ALLOWED_RETRIES, get_settings
from classbuild.llm.exceptions import (
    AuthenticationError,
    EmptyResponseError,
    GroqAPIError,
    GroqClientError,
    GroqConnectionError,
    GroqServerError,
    GroqTimeoutError,
    InvalidJSONError,
    MissingAPIKeyError,
    ModelNotFoundError,
    RateLimitError,
)

STRICT_SCHEMA_MODELS: frozenset[str] = frozenset(
    {"openai/gpt-oss-20b", "openai/gpt-oss-120b"}
)
REASONING_MODELS: frozenset[str] = frozenset(
    {"openai/gpt-oss-20b", "openai/gpt-oss-120b"}
)

_GROQ_KEY_PATTERN = re.compile(r"gsk_[A-Za-z0-9_-]+")


def redact_secrets(text: str) -> str:
    """Replace anything that looks like a Groq API key with [redacted]."""
    if not text:
        return text
    return _GROQ_KEY_PATTERN.sub("[redacted]", str(text))


@dataclass(frozen=True)
class ChatText:
    """Plain-text chat reply returned by GroqClient.chat()."""

    text: str
    finish_reason: str | None = None


class GroqClient:
    """Thin, safe wrapper around the official Groq SDK."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout_seconds: int | None = None,
        max_retries: int | None = None,
        *,
        http_client: Any = None,
    ) -> None:
        settings = get_settings()
        resolved_key = (
            api_key.strip() if isinstance(api_key, str) else settings.groq_api_key
        )
        if not resolved_key:
            raise MissingAPIKeyError(
                "GROQ_API_KEY is missing. Copy .env.example to .env and add your Groq API key."
            )

        self.model = (model.strip() if isinstance(model, str) and model.strip() else settings.groq_model)
        self.timeout_seconds = (
            timeout_seconds
            if isinstance(timeout_seconds, int) and timeout_seconds > 0
            else settings.request_timeout_seconds
        )
        if max_retries is None:
            resolved_retries = settings.max_retries
        else:
            resolved_retries = max(0, min(MAX_ALLOWED_RETRIES, int(max_retries)))
        self.max_retries = resolved_retries

        sdk_kwargs: dict[str, Any] = {
            "api_key": resolved_key,
            "timeout": self.timeout_seconds,
            "max_retries": self.max_retries,
        }
        if http_client is not None:
            sdk_kwargs["http_client"] = http_client

        # API key is passed directly to the SDK and never stored on self.
        self._client = groq.Groq(**sdk_kwargs)

    def supports_strict_schema(self) -> bool:
        """Return True if the configured model supports strict json_schema mode."""
        return self.model in STRICT_SCHEMA_MODELS

    def generate(self, prompt: str) -> str:
        """Send a single plain-text user prompt and return the model reply."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt must be a non-empty string.")
        messages = [{"role": "user", "content": prompt.strip()}]
        response = self._chat(messages)
        return self._extract_text(response)

    def chat(
        self,
        messages: list[dict[str, str]],
        max_completion_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> ChatText:
        """Send multi-turn chat messages and return ChatText(text, finish_reason)."""
        if not messages or not isinstance(messages, list):
            raise ValueError("Messages must be a non-empty list.")
        last = messages[-1]
        if (
            not isinstance(last, dict)
            or last.get("role") != "user"
            or not isinstance(last.get("content"), str)
            or not last["content"].strip()
        ):
            raise ValueError("The last message must be a non-empty user message.")

        extra: dict[str, Any] = {}
        if max_completion_tokens is not None:
            extra["max_completion_tokens"] = max_completion_tokens
        if reasoning_effort is not None and self.model in REASONING_MODELS:
            extra["reasoning_effort"] = reasoning_effort

        response = self._chat(messages, **extra)
        text = self._extract_text(response)
        finish_reason = self._finish_reason(response)
        return ChatText(text=text, finish_reason=finish_reason)

    def generate_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        schema_name: str,
        system_prompt: str | None = None,
        max_completion_tokens: int | None = None,
        reasoning_effort: str | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Request structured JSON matching schema and return decoded dict."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt must be a non-empty string.")

        messages: list[dict[str, str]] = []
        if self.supports_strict_schema():
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            response_format: dict[str, Any] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": schema,
                },
            }
        else:
            schema_note = (
                "Return ONLY a valid JSON object that strictly conforms to this JSON Schema:\n"
                + json.dumps(schema, ensure_ascii=False)
            )
            combined_system = (
                f"{system_prompt}\n\n{schema_note}" if system_prompt else schema_note
            )
            messages.append({"role": "system", "content": combined_system})
            response_format = {"type": "json_object"}

        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": prompt})

        extra: dict[str, Any] = {}
        if max_completion_tokens is not None:
            extra["max_completion_tokens"] = max_completion_tokens
        if reasoning_effort is not None and self.model in REASONING_MODELS:
            extra["reasoning_effort"] = reasoning_effort

        response = self._chat(messages, response_format=response_format, **extra)
        finish_reason = self._finish_reason(response)
        text = self._extract_text(response)

        if finish_reason == "length":
            raise InvalidJSONError(
                "The model response was cut off before finishing the JSON output.",
                category="truncated",
                finish_reason=finish_reason,
                failed_generation=text,
            )

        try:
            decoded = json.loads(text)
        except json.JSONDecodeError as exc:
            raise InvalidJSONError(
                f"The model returned invalid JSON: {exc.msg}.",
                category="invalid_json",
                finish_reason=finish_reason,
                failed_generation=text,
            ) from exc

        if not isinstance(decoded, dict):
            raise InvalidJSONError(
                "The model returned JSON, but not a JSON object.",
                category="invalid_json",
                finish_reason=finish_reason,
                failed_generation=text,
            )
        return decoded

    def _chat(
        self,
        messages: list[dict[str, str]],
        response_format: dict[str, Any] | None = None,
        **extra: Any,
    ) -> Any:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            **extra,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format

        try:
            return self._client.chat.completions.create(**kwargs)
        except groq.APITimeoutError as exc:
            raise GroqTimeoutError(
                f"Groq request timed out after {self.timeout_seconds} seconds. Please try again."
            ) from exc
        except groq.APIConnectionError as exc:
            detail = redact_secrets(str(exc))
            raise GroqConnectionError(
                f"Could not connect to Groq. Check your internet connection and try again. ({detail})"
            ) from exc
        except groq.APIStatusError as exc:
            raise self._translate_status_error(exc) from exc
        except groq.GroqError as exc:
            detail = redact_secrets(str(exc))
            raise GroqAPIError(f"Groq API error: {detail}") from exc

    def _finish_reason(self, response: Any) -> str | None:
        choices = getattr(response, "choices", None)
        if not choices:
            return None
        return getattr(choices[0], "finish_reason", None)

    def _extract_text(self, response: Any) -> str:
        choices = getattr(response, "choices", None)
        if not choices:
            raise EmptyResponseError("Groq returned no completion choices.")
        choice = choices[0]
        message = getattr(choice, "message", None)
        content = getattr(message, "content", None) if message is not None else None
        finish_reason = getattr(choice, "finish_reason", None)
        if not isinstance(content, str) or not content.strip():
            if finish_reason == "length":
                raise EmptyResponseError(
                    "Groq returned an empty response because the token limit was reached."
                )
            raise EmptyResponseError("Groq returned an empty response.")
        return content.strip()

    def _translate_status_error(self, exc: groq.APIStatusError) -> GroqClientError:
        status = getattr(exc, "status_code", None)
        code = self._error_code(exc)
        detail = self._error_detail(exc)

        if status == 400 and code == "json_validate_failed":
            failed_gen = self._failed_generation(exc)
            return InvalidJSONError(
                f"Groq could not produce valid JSON matching the schema: {detail}",
                category="json_validate_failed",
                failed_generation=failed_gen,
            )
        if status in (401, 403):
            return AuthenticationError(
                f"Groq authentication failed (HTTP {status}). Check your GROQ_API_KEY. {detail}".strip()
            )
        if status == 404:
            return ModelNotFoundError(
                f"Groq model '{self.model}' was not found (HTTP 404). {detail}".strip()
            )
        if status == 429:
            return RateLimitError(
                f"Groq rate limit reached (HTTP 429). Please wait a moment and try again. {detail}".strip()
            )
        if status is not None and 500 <= status <= 504:
            return GroqServerError(
                f"Groq service is temporarily unavailable (HTTP {status}). Please try again. {detail}".strip()
            )
        return GroqAPIError(
            f"Groq API request failed (HTTP {status}): {detail}".strip()
        )

    def _error_body(self, exc: Any) -> dict[str, Any]:
        body = getattr(exc, "body", None)
        if isinstance(body, dict):
            return body
        return {}

    def _error_code(self, exc: Any) -> str | None:
        body = self._error_body(exc)
        err = body.get("error")
        if isinstance(err, dict):
            code = err.get("code")
            if isinstance(code, str):
                return code
        return None

    def _failed_generation(self, exc: Any) -> str | None:
        body = self._error_body(exc)
        err = body.get("error")
        if isinstance(err, dict):
            fg = err.get("failed_generation")
            if isinstance(fg, str):
                return fg
        return None

    def _error_detail(self, exc: Any) -> str:
        body = self._error_body(exc)
        err = body.get("error")
        if isinstance(err, dict) and isinstance(err.get("message"), str):
            return redact_secrets(err["message"])
        msg = getattr(exc, "message", None)
        if isinstance(msg, str) and msg.strip():
            return redact_secrets(msg.strip())
        return redact_secrets(str(exc))
