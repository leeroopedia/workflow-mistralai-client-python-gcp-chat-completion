# Mistral AI GCP Chat Completion

> Chat and code completion using Mistral AI models deployed on Google Cloud Vertex AI.

## Overview

### What is this?

A ready-to-use workflow for running Mistral AI language models through Google Cloud's Vertex AI platform. It wraps the `mistralai-gcp` SDK to provide both **chat completion** (conversational AI) and **fill-in-the-middle** (code completion) capabilities with GCP-native authentication and infrastructure.

### Why use this?

If your organization runs on Google Cloud, you likely need Mistral models to go through GCP's managed infrastructure for compliance, networking, and billing. This workflow handles the GCP-specific setup — Application Default Credentials, Vertex AI URL rewriting, legacy model ID translation — so you can focus on building with the models.

### When to use this?

Use this when you have Mistral models enabled on Vertex AI and need to:
- Make chat completion requests through GCP infrastructure
- Run code completion (FIM) tasks with Codestral models on Vertex AI
- Integrate Mistral into a GCP-native Python application

**Example use cases:**
- Building a chatbot backed by Mistral Large on GCP
- Adding AI-powered code completion to a developer tool using Codestral
- Running batch inference through Vertex AI with GCP billing and compliance

---

## Quick Start

### Prerequisites

- Python 3.10+
- A GCP project with the Mistral API enabled on Vertex AI
- Google Cloud CLI installed (`gcloud`)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-mistralai-client-python-gcp-chat-completion.git
cd workflow-mistralai-client-python-gcp-chat-completion
pip install -r requirements.txt
```

### Authentication

```bash
# Authenticate with Google Cloud (one-time setup)
gcloud auth application-default login

# Set your GCP project ID
export GCP_PROJECT_ID="your-gcp-project-id"
```

### Basic Usage

```bash
# Chat completion
python scripts/chat_completion.py --message "What is the best French cheese?"

# Async chat completion
python scripts/async_chat_completion.py --message "Explain quantum computing"

# Code completion (FIM)
python scripts/fim_completion.py --prompt "def fibonacci(n):" --suffix "    return result"
```

---

## Project Structure

```
workflow-mistralai-client-python-gcp-chat-completion/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml            # Default model and GCP parameters
├── src/
│   ├── client/
│   │   ├── __init__.py
│   │   └── gcp_client.py       # MistralGoogleCloud client initialization
│   ├── inference/
│   │   ├── __init__.py
│   │   ├── chat.py             # Chat completion (sync + async)
│   │   └── fim.py              # Fill-in-the-middle code completion
│   └── models/
│       ├── __init__.py
│       └── response.py         # Response extraction and formatting
├── scripts/
│   ├── chat_completion.py      # CLI entry point for chat
│   ├── async_chat_completion.py # CLI entry point for async chat
│   └── fim_completion.py       # CLI entry point for FIM
├── examples/
│   ├── basic_chat.py           # Minimal sync chat example
│   ├── async_chat.py           # Minimal async chat example
│   └── fim_code_completion.py  # Minimal FIM example
├── tests/
│   └── test_response.py        # Unit tests for response processing
└── .gitignore
```

**Why this structure?** This is an inference workflow with two distinct completion modes (chat and FIM). The `src/` package separates client initialization, inference logic, and response handling into independent modules. The `scripts/` directory provides full-featured CLI entry points, while `examples/` contains minimal code snippets for quick reference.

---

## Configuration

### YAML Config File

The `config/default.yaml` file provides default parameters that scripts can load:

```bash
python scripts/chat_completion.py --config config/default.yaml --message "Hello"
```

CLI arguments override config file values.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--project-id` | GCP project ID | `GCP_PROJECT_ID` env var |
| `--region` | GCP region for Vertex AI | `europe-west4` |
| `--model` | Mistral model ID | `mistral-large-2407` |
| `--system-prompt` | System message for the model | None |
| `--temperature` | Sampling temperature (0.0–1.0) | Model default |
| `--max-tokens` | Maximum tokens in response | Model default |

### Environment Variables

| Variable | Description |
|----------|-------------|
| `GCP_PROJECT_ID` | Your Google Cloud project ID |

---

## Detailed Usage

### Step-by-Step Guide

**Step 1: Enable Mistral on GCP**

Enable the Mistral API through the Vertex AI Model Garden in your GCP project.

**Step 2: Authenticate**

```bash
gcloud auth application-default login
```

The SDK uses Application Default Credentials (ADC) automatically. You can also provide an explicit access token via the `--access-token` flag or by setting it in code.

**Step 3: Run Chat Completion**

```bash
# Simple question
python scripts/chat_completion.py -m "What is the capital of France?"

# With a system prompt
python scripts/chat_completion.py -m "Write a haiku" --system-prompt "You are a poet."

# With custom parameters
python scripts/chat_completion.py -m "Explain relativity" \
    --model mistral-large-2407 \
    --temperature 0.3 \
    --max-tokens 2048 \
    --region us-central1
```

**Step 4: Run FIM Code Completion**

```bash
# Simple code completion
python scripts/fim_completion.py --prompt "def factorial(n):"

# With suffix context
python scripts/fim_completion.py \
    --prompt "def parse_json(filepath):\n    " \
    --suffix "\n    return data" \
    --model codestral-2405
```

### URL Rewriting

The `mistralai-gcp` SDK automatically rewrites request URLs to the Vertex AI endpoint format:

```
https://{region}-aiplatform.googleapis.com/v1/projects/{project}/locations/{region}/publishers/mistralai/models/{model}:rawPredict
```

Legacy model IDs are translated automatically (e.g., `codestral-2405` becomes `codestral@2405`).

### Supported Models

| Model | Use Case | API |
|-------|----------|-----|
| `mistral-large-2407` | General chat completion | `chat.complete` |
| `mistral-nemo-2407` | Lightweight chat | `chat.complete` |
| `codestral-2405` | Code completion (FIM) | `fim.complete` |

---

## Development

### Running Tests

```bash
pytest tests/
```

### Syntax Check

```bash
python -m py_compile src/client/gcp_client.py
python -m py_compile src/inference/chat.py
python -m py_compile src/inference/fim.py
```

---

## References

- [Mistral AI Python Client](https://github.com/mistralai/client-python) — Source SDK
- [Mistral AI Documentation](https://docs.mistral.ai) — Official API docs
- [GCP Vertex AI Deployment Guide](https://docs.mistral.ai/deployment/cloud/vertex/) — Deploying Mistral on GCP

---

## License

Apache 2.0
