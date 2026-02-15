"""
Response processing utilities.

Helper functions for extracting content and metadata from Mistral API
response objects returned by chat and FIM completions.
"""

from typing import Any, Dict


def extract_chat_content(response: Any) -> str:
    """Extract the generated text from a chat completion response.

    Args:
        response: ChatCompletionResponse from the Mistral API.

    Returns:
        The generated text content from the first choice.

    Raises:
        IndexError: If the response contains no choices.
    """
    return response.choices[0].message.content


def extract_fim_content(response: Any) -> str:
    """Extract the generated text from a FIM completion response.

    Args:
        response: FIMCompletionResponse from the Mistral API.

    Returns:
        The generated text content from the first choice.

    Raises:
        IndexError: If the response contains no choices.
    """
    return response.choices[0].message.content


def format_usage(response: Any) -> Dict[str, int]:
    """Extract token usage statistics from a response.

    Args:
        response: Any Mistral API response with a usage field.

    Returns:
        Dictionary with prompt_tokens, completion_tokens, and total_tokens.
    """
    usage = response.usage
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
    }
