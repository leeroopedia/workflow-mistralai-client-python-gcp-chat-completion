#!/usr/bin/env python3
"""
Run a chat completion request using Mistral models on GCP Vertex AI.

Usage:
    python scripts/chat_completion.py --message "What is the best French cheese?"
    python scripts/chat_completion.py --message "Explain quantum computing" --model mistral-large-2407
    python scripts/chat_completion.py --config config/default.yaml --message "Hello"
    python scripts/chat_completion.py --message "Tell me a joke" --system-prompt "You are a comedian."
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client.gcp_client import create_client
from src.inference.chat import run_chat_completion
from src.models.response import extract_chat_content, format_usage

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load configuration from a YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main() -> None:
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
        "--config", "-c",
        default=None,
        help="Path to YAML configuration file (default: config/default.yaml).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Mistral model ID (e.g., mistral-large-2407).",
    )
    parser.add_argument(
        "--project-id",
        default=None,
        help="GCP project ID (or set GCP_PROJECT_ID env var).",
    )
    parser.add_argument(
        "--region",
        default=None,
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

    # Load config file if specified
    config = {}
    if args.config:
        config = load_config(args.config)

    # Resolve parameters (CLI args override config)
    gcp_config = config.get("gcp", {})
    model_config = config.get("model", {})
    chat_config = config.get("chat", {})

    project_id = args.project_id or gcp_config.get("project_id")
    region = args.region or gcp_config.get("region", "europe-west4")
    model = args.model or model_config.get("name", "mistral-large-2407")
    system_prompt = args.system_prompt or chat_config.get("system_prompt")
    temperature = args.temperature if args.temperature is not None else model_config.get("temperature")
    max_tokens = args.max_tokens if args.max_tokens is not None else model_config.get("max_tokens")

    logger.info("Starting Mistral GCP Chat Completion")

    # Step 1: Initialize client
    client = create_client(
        project_id=project_id,
        region=region,
    )

    # Step 2: Run chat completion
    response = run_chat_completion(
        client=client,
        user_message=args.message,
        model=model,
        system_prompt=system_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    # Step 3: Process response
    content = extract_chat_content(response)
    usage = format_usage(response)

    print("\n" + "=" * 60)
    print("RESPONSE")
    print("=" * 60)
    print(content)
    print("\n" + "-" * 60)
    print(f"Model: {response.model}")
    print(f"Usage: {usage['prompt_tokens']} prompt + {usage['completion_tokens']} completion = {usage['total_tokens']} total tokens")

    logger.info("Chat completion finished successfully")


if __name__ == "__main__":
    main()
