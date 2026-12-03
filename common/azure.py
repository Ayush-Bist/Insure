"""Azure settings shared by the knowledge service (embeddings, blob storage) and the
assistant (chat). Values come from the environment / .env; nothing here is hard-coded.

  AZURE_OPENAI_ENDPOINT              https://<resource>.openai.azure.com
  AZURE_OPENAI_API_KEY               key 1 or key 2 from "Keys and Endpoint"
  AZURE_OPENAI_API_VERSION           default 2024-10-21 (GA; supports tools and embedding dimensions)
  AZURE_OPENAI_CHAT_DEPLOYMENT       deployment name of a chat model (assistant)
  AZURE_OPENAI_EMBEDDING_DEPLOYMENT  deployment name of an embedding model (knowledge)
  AZURE_STORAGE_CONNECTION_STRING    storage account "Access keys" -> connection string
  AZURE_STORAGE_CONTAINER            default insureco-documents
"""
from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_API_VERSION = "2024-10-21"


@dataclass(frozen=True)
class AzureOpenAISettings:
    endpoint: str
    api_key: str
    api_version: str


def openai_settings() -> AzureOpenAISettings:
    endpoint, key = os.getenv("AZURE_OPENAI_ENDPOINT", ""), os.getenv("AZURE_OPENAI_API_KEY", "")
    missing = [n for n, v in (("AZURE_OPENAI_ENDPOINT", endpoint), ("AZURE_OPENAI_API_KEY", key)) if not v]
    if missing:
        raise RuntimeError(f"Azure OpenAI is selected but {', '.join(missing)} is not set (add it to .env)")
    return AzureOpenAISettings(endpoint.rstrip("/"), key, os.getenv("AZURE_OPENAI_API_VERSION") or DEFAULT_API_VERSION)


def openai_configured(deployment_var: str) -> bool:
    return all(os.getenv(v) for v in ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", deployment_var))


def require(var: str) -> str:
    value = os.getenv(var, "")
    if not value:
        raise RuntimeError(f"{var} is not set (add it to .env)")
    return value
