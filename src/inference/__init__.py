"""Inference modules for chat completion and FIM on GCP Vertex AI."""

from src.inference.chat import run_chat_completion, run_chat_completion_async
from src.inference.fim import run_fim_completion

__all__ = ["run_chat_completion", "run_chat_completion_async", "run_fim_completion"]
