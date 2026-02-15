"""Unit tests for response processing utilities."""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.response import extract_chat_content, extract_fim_content, format_usage


def _make_response(content: str = "Hello!", prompt_tokens: int = 10,
                   completion_tokens: int = 5, total_tokens: int = 15,
                   model: str = "mistral-large-2407") -> SimpleNamespace:
    """Create a mock response object matching the Mistral API structure."""
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        ),
        model=model,
    )


def test_extract_chat_content():
    response = _make_response(content="Paris is the capital of France.")
    assert extract_chat_content(response) == "Paris is the capital of France."


def test_extract_fim_content():
    response = _make_response(content="if n <= 1:\n        return n")
    assert extract_fim_content(response) == "if n <= 1:\n        return n"


def test_format_usage():
    response = _make_response(prompt_tokens=20, completion_tokens=30, total_tokens=50)
    usage = format_usage(response)
    assert usage == {
        "prompt_tokens": 20,
        "completion_tokens": 30,
        "total_tokens": 50,
    }


def test_extract_content_empty():
    response = _make_response(content="")
    assert extract_chat_content(response) == ""
