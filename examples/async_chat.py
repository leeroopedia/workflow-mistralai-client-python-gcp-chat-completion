#!/usr/bin/env python3
"""
Minimal example: asynchronous chat completion with Mistral on GCP Vertex AI.

Prerequisites:
    1. pip install -r requirements.txt
    2. gcloud auth application-default login
    3. export GCP_PROJECT_ID="your-project-id"
"""

import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client.gcp_client import create_client
from src.inference.chat import run_chat_completion_async
from src.models.response import extract_chat_content


async def main():
    client = create_client(project_id=os.environ["GCP_PROJECT_ID"])

    response = await run_chat_completion_async(
        client=client,
        user_message="What is the best French cheese?",
        model="mistral-large-2407",
    )

    print(extract_chat_content(response))


if __name__ == "__main__":
    asyncio.run(main())
