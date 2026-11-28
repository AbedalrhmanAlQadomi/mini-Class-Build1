"""Unit tests for CourseGenerator, structured_output retry rules, and GroqClient.generate_json()."""

from __future__ import annotations

import json
import types
import unittest
from typing import Any
from unittest.mock import MagicMock, patch

import groq
import httpx

from classbuild.course_config import CourseConfig, validate_course_config
from classbuild.llm import (
    AuthenticationError,
    EmptyResponseError,
    GroqAPIError,
    GroqClient,
    GroqServerError,
    InvalidJSONError,
    RateLimitError,
)
from classbuild.services.course_generator import (
    MAX_COMPLETION_TOKENS,
    REASONING_EFFORT,
    RETRY_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    CourseGenerator,
    OutlineValidationError,
    build_prompt,
    outline_json_schema,
)
from classbuild.services.structured_output import (
    LOG_PREVIEW_CHARS,
    StructuredGenerationError,
)
from tests.fixtures import valid_outline


class FakeClient:
    """Reusable fake GroqClient for unit tests."""

    def __init__(self, *responses: Any, model: str = "openai/gpt-oss-20b") -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.chat_calls: list[dict[str, Any]] = []
        self.model = model

    def generate_json(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        nxt = self.responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> Any:
        self.chat_calls.append({"messages": messages, **kwargs})
        nxt = self.responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def json_failure(
    category: str = "json_validate_failed",
    failed_generation: str = "{bad json",
    finish_reason: str | None = None,
) -> InvalidJSONError:
    return InvalidJSONError(
        "JSON failed",
        category=category,
        finish_reason=finish_reason,
        failed_generation=failed_generation,
    )


def make_config(
    topic: str = "Python Programming",
    difficulty: str = "Beginner",
    lesson_count: int = 4,
) -> CourseConfig:
    return validate_course_config(topic, difficulty, lesson_count)


def fake_completion(content: str | None, finish_reason: str = "stop") -> Any:
    msg = types.SimpleNamespace(content=content)
    choice = types.SimpleNamespace(message=msg, finish_reason=finish_reason)
    return types.SimpleNamespace(choices=[choice])


def groq_400(body: dict[str, Any]) -> groq.BadRequestError:
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(400, json=body, request=request)
    return groq.BadRequestError("Bad request", response=response, body=body)


class SuccessfulGenerationTests(unittest.TestCase):
    def test_success_on_first_attempt(self) -> None:
        client = FakeClient(valid_outline(4, "Beginner"))
        outline = CourseGenerator(client).generate_outline(make_config(lesson_count=4))
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(len(outline.lessons), 4)

    def test_request_settings(self) -> None:
        client = FakeClient(valid_outline(3, "Beginner"))
        CourseGenerator(client).generate_outline(make_config(lesson_count=3))
        call = client.calls[0]
        self.assertEqual(call["system_prompt"], SYSTEM_PROMPT)
        self.assertEqual(call["max_completion_tokens"], MAX_COMPLETION_TOKENS)
        self.assertEqual(call["reasoning_effort"], REASONING_EFFORT)

    def test_prompt_contains_request(self) -> None:
        client = FakeClient(valid_outline(4, "Intermediate"))
        CourseGenerator(client).generate_outline(
            make_config(topic="Data Structures", difficulty="Intermediate", lesson_count=4)
        )
        prompt = client.calls[0]["prompt"]
        self.assertIn("Data Structures", prompt)
        self.assertIn("Intermediate", prompt)
        self.assertIn("exactly 4", prompt)


class RetryTests(unittest.TestCase):
    def test_first_attempt_fails_second_succeeds(self) -> None:
        client = FakeClient(json_failure(), valid_outline(3, "Beginner"))
        with self.assertLogs("classbuild.services.course_generator", level="WARNING") as logs:
            outline = CourseGenerator(client).generate_outline(make_config(lesson_count=3))
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(client.calls[1]["system_prompt"], RETRY_SYSTEM_PROMPT)
        self.assertEqual(len(outline.lessons), 3)
        self.assertTrue(any("json_validate_failed" in line for line in logs.output))

    def test_truncated_output_is_retried(self) -> None:
        client = FakeClient(
            json_failure(category="truncated", finish_reason="length"),
            valid_outline(3, "Beginner"),
        )
        outline = CourseGenerator(client).generate_outline(make_config(lesson_count=3))
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(len(outline.lessons), 3)

    def test_both_attempts_fail(self) -> None:
        client = FakeClient(json_failure(), json_failure())
        with self.assertRaises(StructuredGenerationError) as ctx:
            CourseGenerator(client).generate_outline(make_config(lesson_count=3))
        self.assertEqual(len(client.calls), 2)
        self.assertIn("2 attempts", str(ctx.exception))

    def test_log_preview_is_truncated(self) -> None:
        huge = "x" * 5000
        client = FakeClient(json_failure(failed_generation=huge), valid_outline(3, "Beginner"))
        with self.assertLogs("classbuild.services.course_generator", level="WARNING") as logs:
            CourseGenerator(client).generate_outline(make_config(lesson_count=3))
        self.assertLess(len(logs.output[0]), LOG_PREVIEW_CHARS + 200)

    def test_unrelated_errors_are_not_retried(self) -> None:
        errors = (
            AuthenticationError("bad key"),
            RateLimitError("slow down"),
            GroqServerError("500"),
            GroqAPIError("other"),
            EmptyResponseError("empty"),
        )
        for err in errors:
            with self.subTest(error=type(err).__name__):
                client = FakeClient(err)
                with self.assertRaises(type(err)):
                    CourseGenerator(client).generate_outline(make_config(lesson_count=3))
                self.assertEqual(len(client.calls), 1)


class ValidationTests(unittest.TestCase):
    def test_wrong_lesson_count_rejected_without_retry(self) -> None:
        client = FakeClient(valid_outline(2, "Beginner"))
        with self.assertRaises(OutlineValidationError):
            CourseGenerator(client).generate_outline(make_config(lesson_count=3))
        self.assertEqual(len(client.calls), 1)

    def test_invalid_pydantic_data_rejected(self) -> None:
        bad = valid_outline(3, "Beginner")
        del bad["title"]
        client = FakeClient(bad)
        with self.assertRaises(OutlineValidationError):
            CourseGenerator(client).generate_outline(make_config(lesson_count=3))

    def test_difficulty_mismatch_rejected(self) -> None:
        client = FakeClient(valid_outline(3, "Advanced"))
        with self.assertRaises(OutlineValidationError):
            CourseGenerator(client).generate_outline(
                make_config(difficulty="Beginner", lesson_count=3)
            )


class SchemaTests(unittest.TestCase):
    def test_schema_is_strict_mode_friendly(self) -> None:
        schema = outline_json_schema()
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(set(schema["required"]), set(schema["properties"].keys()))
        self.assertIn("title", schema["properties"])
        raw = json.dumps(schema)
        for forbidden in ("minItems", "maxItems", "minLength", "minimum"):
            self.assertNotIn(f'"{forbidden}"', raw)

    def test_build_prompt(self) -> None:
        prompt = build_prompt(make_config(topic="SQL Basics", lesson_count=3))
        self.assertIn("SQL Basics", prompt)


class GenerateJsonTests(unittest.TestCase):
    def _make_client(self, model: str = "openai/gpt-oss-20b") -> tuple[GroqClient, MagicMock]:
        with patch("classbuild.llm.groq_client.groq.Groq") as mock_sdk_cls:
            mock_sdk = MagicMock()
            mock_sdk_cls.return_value = mock_sdk
            client = GroqClient(api_key="gsk_test_123", model=model, max_retries=0)
            return client, mock_sdk

    def test_strict_schema_mode_for_gpt_oss(self) -> None:
        client, sdk = self._make_client("openai/gpt-oss-20b")
        sdk.chat.completions.create.return_value = fake_completion('{"ok": true}')
        res = client.generate_json("hi", {"type": "object"}, "test_schema")
        self.assertEqual(res, {"ok": True})
        sent = sdk.chat.completions.create.call_args.kwargs
        self.assertEqual(sent["response_format"]["type"], "json_schema")
        self.assertTrue(sent["response_format"]["json_schema"]["strict"])

    def test_token_and_reasoning_settings_sent(self) -> None:
        client, sdk = self._make_client("openai/gpt-oss-20b")
        sdk.chat.completions.create.return_value = fake_completion('{"ok": true}')
        client.generate_json(
            "hi",
            {"type": "object"},
            "test_schema",
            max_completion_tokens=1500,
            reasoning_effort="low",
        )
        sent = sdk.chat.completions.create.call_args.kwargs
        self.assertEqual(sent["max_completion_tokens"], 1500)
        self.assertEqual(sent["reasoning_effort"], "low")

    def test_reasoning_effort_skipped_for_non_reasoning_models(self) -> None:
        client, sdk = self._make_client("llama-3.3-70b-versatile")
        sdk.chat.completions.create.return_value = fake_completion('{"ok": true}')
        client.generate_json("hi", {"type": "object"}, "test_schema", reasoning_effort="low")
        sent = sdk.chat.completions.create.call_args.kwargs
        self.assertNotIn("reasoning_effort", sent)

    def test_json_object_mode_for_other_models(self) -> None:
        client, sdk = self._make_client("llama-3.3-70b-versatile")
        sdk.chat.completions.create.return_value = fake_completion('{"ok": true}')
        client.generate_json("hi", {"type": "object", "properties": {}}, "test_schema")
        sent = sdk.chat.completions.create.call_args.kwargs
        self.assertEqual(sent["response_format"], {"type": "json_object"})
        self.assertIn("JSON Schema", sent["messages"][0]["content"])

    def test_json_validate_failed_is_recognized(self) -> None:
        client, sdk = self._make_client()
        sdk.chat.completions.create.side_effect = groq_400(
            {"error": {"code": "json_validate_failed", "message": "bad", "failed_generation": "{"}}
        )
        with self.assertRaises(InvalidJSONError) as ctx:
            client.generate_json("hi", {"type": "object"}, "test_schema")
        self.assertEqual(ctx.exception.category, "json_validate_failed")

    def test_other_400_is_not_a_json_failure(self) -> None:
        client, sdk = self._make_client()
        sdk.chat.completions.create.side_effect = groq_400(
            {"error": {"code": "invalid_request_error", "message": "bad param"}}
        )
        with self.assertRaises(GroqAPIError):
            client.generate_json("hi", {"type": "object"}, "test_schema")

    def test_truncated_output(self) -> None:
        client, sdk = self._make_client()
        sdk.chat.completions.create.return_value = fake_completion('{"a": 1', finish_reason="length")
        with self.assertRaises(InvalidJSONError) as ctx:
            client.generate_json("hi", {"type": "object"}, "test_schema")
        self.assertEqual(ctx.exception.category, "truncated")

    def test_invalid_json_raises(self) -> None:
        client, sdk = self._make_client()
        sdk.chat.completions.create.return_value = fake_completion("not json at all")
        with self.assertRaises(InvalidJSONError):
            client.generate_json("hi", {"type": "object"}, "test_schema")

    def test_empty_response_raises(self) -> None:
        client, sdk = self._make_client()
        sdk.chat.completions.create.return_value = fake_completion("")
        with self.assertRaises(EmptyResponseError):
            client.generate_json("hi", {"type": "object"}, "test_schema")

    def test_text_generation_unchanged(self) -> None:
        client, sdk = self._make_client()
        sdk.chat.completions.create.return_value = fake_completion("Hello learner!")
        out = client.generate("Say hi")
        self.assertEqual(out, "Hello learner!")
        sent = sdk.chat.completions.create.call_args.kwargs
        self.assertNotIn("response_format", sent)


if __name__ == "__main__":
    unittest.main()
