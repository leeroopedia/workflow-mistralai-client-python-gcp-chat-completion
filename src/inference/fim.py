"""
Fill-in-the-Middle (FIM) completion using Mistral models on GCP Vertex AI.

FIM is designed for code completion tasks where you provide a code prefix
(prompt) and optionally a suffix, and the model fills in the middle.
"""

import logging
from typing import Any, Dict, Optional

from mistralai_gcp import MistralGoogleCloud

logger = logging.getLogger(__name__)


def run_fim_completion(
    client: MistralGoogleCloud,
    prompt: str,
    model: str = "codestral-2405",
    suffix: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
) -> Any:
    """Run a synchronous fill-in-the-middle completion request.

    FIM is useful for code completion: provide the code before the cursor
    as `prompt` and the code after the cursor as `suffix`. The model
    generates the code that should go between them.

    Args:
        client: Initialized MistralGoogleCloud client.
        prompt: The code/text prefix (before the insertion point).
        model: FIM-capable Mistral model ID (e.g., "codestral-2405").
        suffix: Optional code/text suffix (after the insertion point).
        temperature: Sampling temperature (0.0 to 1.0).
        max_tokens: Maximum tokens in the response.

    Returns:
        FIMCompletionResponse from the Mistral API.
    """
    logger.info(
        "Sending FIM completion request (model=%s, prompt_length=%d)",
        model,
        len(prompt),
    )

    kwargs: Dict[str, Any] = {"model": model, "prompt": prompt}
    if suffix is not None:
        kwargs["suffix"] = suffix
    if temperature is not None:
        kwargs["temperature"] = temperature
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens

    response = client.fim.complete(**kwargs)

    logger.info(
        "FIM completion received (usage: prompt=%d, completion=%d, total=%d)",
        response.usage.prompt_tokens,
        response.usage.completion_tokens,
        response.usage.total_tokens,
    )
    return response
