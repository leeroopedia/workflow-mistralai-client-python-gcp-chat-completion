#!/usr/bin/env python3
"""
Run an async chat completion request using Mistral models on GCP Vertex AI.

Usage:
    python scripts/async_chat_completion.py --message "What is the best French cheese?"
    python scripts/async_chat_completion.py --message "Explain quantum computing" --model mistral-large-2407
"""

import argparse
import asyncio
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client.gcp_client import create_client
from src.inference.chat import run_chat_completion_async
from src.models.response import extract_chat_content, format_usage

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


async def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--message", "-m",
        required=True,
        help="User message to send to the model.",
    )
    parser.add_argument(
        "--model",
        default="mistral-large-2407",
        help="Mistral model ID (default: mistral-large-2407).",
    )
    parser.add_argument(
        "--project-id",
        default=None,
        help="GCP project ID (or set GCP_PROJECT_ID env var).",
    )
    parser.add_argument(
        "--region",
        default="europe-west4",
        help="GCP region (default: europe-west4).",
    )
    parser.add_argument(
        "--system-prompt",
        default=None,
        help="System prompt to guide the model's behavior.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature (0.0 to 1.0).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Maximum tokens in the response.",
    )
    args = parser.parse_args()

    logger.info("Starting async Mistral GCP Chat Completion")

    client = create_client(
        project_id=args.project_id,
        region=args.region,
    )

    response = await run_chat_completion_async(
        client=client,
        user_message=args.message,
        model=args.model,
        system_prompt=args.system_prompt,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )

    content = extract_chat_content(response)
    usage = format_usage(response)

    print("\n" + "=" * 60)
    print("RESPONSE")
    print("=" * 60)
    print(content)
    print("\n" + "-" * 60)
    print(f"Model: {response.model}")
    print(f"Usage: {usage['prompt_tokens']} prompt + {usage['completion_tokens']} completion = {usage['total_tokens']} total tokens")

    logger.info("Async chat completion finished successfully")


if __name__ == "__main__":
    asyncio.run(main())
