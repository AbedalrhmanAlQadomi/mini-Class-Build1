"""Custom exception hierarchy for Groq API interactions."""

from __future__ import annotations


class GroqClientError(Exception):
    """Base class for all Groq client failures."""


class MissingAPIKeyError(GroqClientError):
    """Raised when GROQ_API_KEY is not configured."""


class AuthenticationError(GroqClientError):
    """Raised when the Groq API key is invalid or unauthorised (HTTP 401/403)."""


class ModelNotFoundError(GroqClientError):
    """Raised when the configured Groq model does not exist (HTTP 404)."""


class RateLimitError(GroqClientError):
    """Raised when Groq rate or token limits are exceeded (HTTP 429)."""


class GroqTimeoutError(GroqClientError):
    """Raised when a Groq request exceeds the configured timeout."""


class GroqConnectionError(GroqClientError):
    """Raised when Groq cannot be reached due to network/DNS/proxy issues."""


class GroqServerError(GroqClientError):
    """Raised when Groq returns a 5xx server error."""


class EmptyResponseError(GroqClientError):
    """Raised when Groq returns a response with no usable text."""


class InvalidJSONError(GroqClientError):
    """Raised when structured JSON generation fails or is truncated."""

    def __init__(
        self,
        message: str,
        *,
        category: str = "invalid_json",
        finish_reason: str | None = None,
        failed_generation: str | None = None,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.finish_reason = finish_reason
        self.failed_generation = failed_generation


class GroqAPIError(GroqClientError):
    """Raised for any other unexpected Groq API error."""
