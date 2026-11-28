"""Manual Groq API connection check script (Step 1)."""

from __future__ import annotations

import sys

from classbuild.llm import GroqClient, GroqClientError

SAMPLE_PROMPT = "Explain a Python variable to a beginner in 3 bullet points."


def main(argv: list[str] | None = None) -> int:
    """Send one short prompt to Groq and report [OK] or [FAILED]."""
    args = sys.argv[1:] if argv is None else argv
    prompt = " ".join(args).strip() or SAMPLE_PROMPT

    try:
        client = GroqClient()
        print(f"Model:  {client.model}")
        print(f"Prompt: {prompt}")
        reply = client.generate(prompt)
    except GroqClientError as exc:
        print(f"[FAILED] {exc}")
        return 1
    except Exception as exc:
        print(f"[FAILED] Unexpected error: {exc}")
        return 1

    print(f"[OK] Reply:\n{reply}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
