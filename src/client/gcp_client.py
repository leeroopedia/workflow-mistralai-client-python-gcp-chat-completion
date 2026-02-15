"""
MistralGoogleCloud client initialization.

Handles GCP authentication (Application Default Credentials or explicit token),
project/region configuration, and client lifecycle management.
"""

import logging
import os
from typing import Optional

from mistralai_gcp import MistralGoogleCloud

logger = logging.getLogger(__name__)


def create_client(
    project_id: Optional[str] = None,
    region: str = "europe-west4",
    access_token: Optional[str] = None,
    timeout_ms: Optional[int] = None,
) -> MistralGoogleCloud:
    """Create and return a MistralGoogleCloud client.

    The client authenticates using Google Application Default Credentials (ADC)
    unless an explicit access_token is provided. Project ID is resolved in this
    order: explicit argument > GCP_PROJECT_ID env var > ADC auto-detection.

    Args:
        project_id: GCP project ID. Falls back to GCP_PROJECT_ID env var,
            then to the project detected from ADC.
        region: GCP region for Vertex AI (default: europe-west4).
        access_token: Explicit OAuth2 token. Bypasses ADC when provided.
        timeout_ms: Request timeout in milliseconds.

    Returns:
        Configured MistralGoogleCloud client instance.

    Raises:
        ValueError: If project_id cannot be resolved from any source.
        google.auth.exceptions.DefaultCredentialsError: If ADC is not configured.
    """
    resolved_project_id = project_id or os.environ.get("GCP_PROJECT_ID")

    logger.info(
        "Initializing MistralGoogleCloud client (region=%s, project_id=%s)",
        region,
        resolved_project_id or "<auto-detect from ADC>",
    )

    client = MistralGoogleCloud(
        region=region,
        project_id=resolved_project_id,
        access_token=access_token,
        timeout_ms=timeout_ms,
    )

    logger.info("MistralGoogleCloud client initialized successfully")
    return client
