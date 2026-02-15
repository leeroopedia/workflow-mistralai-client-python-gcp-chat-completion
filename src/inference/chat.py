"""
Chat completion inference using Mistral models on GCP Vertex AI.

Supports both synchronous and asynchronous request patterns with
configurable model parameters.
"""

import logging
from typing import Any, Dict, List, Optional

from mistralai_gcp import MistralGoogleCloud
from mistralai_gcp.models import ChatCompletionResponse

logger = logging.getLogger(__name__)


def _build_messages(
    user_message: str,
    system_prompt: Optional[str] = None,
    conversation_history: Optional[List[Dict[str, str]]] = None,
) -> List[Dict[str, Any]]:
    """Build the message list for a chat completion request.

    Args:
        user_message: The user's input message.
        system_prompt: Optional system prompt to guide model behavior.
        conversation_history: Optional prior conversation turns,
            each with 'role' and 'content' keys.

    Returns:
        List of message dicts ready for the Mistral API.
    """
    messages: List[Dict[str, Any]] = []

    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    if conversation_history:
        messages.extend(conversation_history)

    messages.append({"role": "user", "content": user_message})
    return messages


def run_chat_completion(
    client: MistralGoogleCloud,
    user_message: str,
    model: str = "mistral-large-2407",
    system_prompt: Optional[str] = None,
    conversation_history: Optional[List[Dict[str, str]]] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    max_tokens: Optional[int] = None,
) -> ChatCompletionResponse:
    """Run a synchronous chat completion request.

    Args:
        client: Initialized MistralGoogleCloud client.
        user_message: The user's input text.
        model: Mistral model ID (e.g., "mistral-large-2407").
        system_prompt: Optional system message.
        conversation_history: Optional previous conversation turns.
        temperature: Sampling temperature (0.0 to 1.0).
        top_p: Nucleus sampling threshold.
        max_tokens: Maximum tokens in the response.

    Returns:
        ChatCompletionResponse from the Mistral API.
    """
    messages = _build_messages(user_message, system_prompt, conversation_history)

    logger.info(
        "Sending chat completion request (model=%s, messages=%d)",
        model,
        len(messages),
    )

    kwargs: Dict[str, Any] = {"model": model, "messages": messages}
    if temperature is not None:
        kwargs["temperature"] = temperature
    if top_p is not None:
        kwargs["top_p"] = top_p
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens

    response = client.chat.complete(**kwargs)

    logger.info(
        "Chat completion received (usage: prompt=%d, completion=%d, total=%d)",
        response.usage.prompt_tokens,
        response.usage.completion_tokens,
        response.usage.total_tokens,
    )
    return response


async def run_chat_completion_async(
    client: MistralGoogleCloud,
    user_message: str,
    model: str = "mistral-large-2407",
    system_prompt: Optional[str] = None,
    conversation_history: Optional[List[Dict[str, str]]] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    max_tokens: Optional[int] = None,
) -> ChatCompletionResponse:
    """Run an asynchronous chat completion request.

    Args:
        client: Initialized MistralGoogleCloud client.
        user_message: The user's input text.
        model: Mistral model ID (e.g., "mistral-large-2407").
        system_prompt: Optional system message.
        conversation_history: Optional previous conversation turns.
        temperature: Sampling temperature (0.0 to 1.0).
        top_p: Nucleus sampling threshold.
        max_tokens: Maximum tokens in the response.

    Returns:
        ChatCompletionResponse from the Mistral API.
    """
    messages = _build_messages(user_message, system_prompt, conversation_history)

    logger.info(
        "Sending async chat completion request (model=%s, messages=%d)",
        model,
        len(messages),
    )

    kwargs: Dict[str, Any] = {"model": model, "messages": messages}
    if temperature is not None:
        kwargs["temperature"] = temperature
    if top_p is not None:
        kwargs["top_p"] = top_p
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens

    response = await client.chat.complete_async(**kwargs)

    logger.info(
        "Async chat completion received (usage: prompt=%d, completion=%d, total=%d)",
        response.usage.prompt_tokens,
        response.usage.completion_tokens,
        response.usage.total_tokens,
    )
    return response
