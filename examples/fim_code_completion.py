#!/usr/bin/env python3
"""
Minimal example: Fill-in-the-Middle code completion with Mistral on GCP Vertex AI.

FIM is designed for code completion. Provide code before and after the cursor,
and the model generates what should go in between.

Prerequisites:
    1. pip install -r requirements.txt
    2. gcloud auth application-default login
    3. export GCP_PROJECT_ID="your-project-id"
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client.gcp_client import create_client
from src.inference.fim import run_fim_completion
from src.models.response import extract_fim_content

client = create_client(project_id=os.environ["GCP_PROJECT_ID"])

# FIM: provide code before and after the cursor
prompt = "def fibonacci(n):\n    "
suffix = "\n    return result"

response = run_fim_completion(
    client=client,
    prompt=prompt,
    model="codestral-2405",
    suffix=suffix,
    temperature=0.2,
    max_tokens=256,
)

generated = extract_fim_content(response)
print(f"Complete function:\n{prompt}{generated}{suffix}")
