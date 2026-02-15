#!/usr/bin/env python3
"""
Run a Fill-in-the-Middle (FIM) code completion using Mistral on GCP Vertex AI.

FIM is useful for code completion: provide code before the cursor as the prompt
and code after the cursor as the suffix. The model fills in the gap.

Usage:
    python scripts/fim_completion.py --prompt "def fibonacci(n):"
    python scripts/fim_completion.py --prompt "def fibonacci(n):" --suffix "    return result"
    python scripts/fim_completion.py --prompt "import json\n\ndef parse_config(" --model codestral-2405
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client.gcp_client import create_client
from src.inference.fim import run_fim_completion
from src.models.response import extract_fim_content, format_usage

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--prompt", "-p",
        required=True,
        help="Code/text prefix (before the insertion point).",
    )
    parser.add_argument(
        "--suffix", "-s",
        default=None,
        help="Code/text suffix (after the insertion point).",
    )
    parser.add_argument(
        "--model",
        default="codestral-2405",
        help="FIM-capable model ID (default: codestral-2405).",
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
        "--temperature",
        type=float,
        default=0.2,
        help="Sampling temperature (default: 0.2).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Maximum tokens in the response (default: 512).",
    )
    args = parser.parse_args()

    logger.info("Starting Mistral GCP FIM Completion")

    client = create_client(
        project_id=args.project_id,
        region=args.region,
    )

    response = run_fim_completion(
        client=client,
        prompt=args.prompt,
        model=args.model,
        suffix=args.suffix,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )

    content = extract_fim_content(response)
    usage = format_usage(response)

    print("\n" + "=" * 60)
    print("FIM COMPLETION")
    print("=" * 60)
    if args.suffix:
        print(f"{args.prompt}<<<GENERATED>>>{args.suffix}")
        print()
        print("Generated fill:")
    print(content)
    print("\n" + "-" * 60)
    print(f"Model: {response.model}")
    print(f"Usage: {usage['prompt_tokens']} prompt + {usage['completion_tokens']} completion = {usage['total_tokens']} total tokens")

    logger.info("FIM completion finished successfully")


if __name__ == "__main__":
    main()
