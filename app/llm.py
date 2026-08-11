"""Thin wrapper around the Ollama cloud API.

Ollama's cloud-hosted models (such as gpt-oss:120b) are reached through the
same client as a local install, authenticated with a bearer API key against
https://ollama.com. Model calls are issued here and consumed by the LangGraph
workflow in graph.py.
"""

import os

from dotenv import load_dotenv
from ollama import Client

load_dotenv()

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "https://ollama.com")
OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gpt-oss:120b-cloud")

_headers = {"Authorization": f"Bearer {OLLAMA_API_KEY}"} if OLLAMA_API_KEY else {}
client = Client(host=OLLAMA_HOST, headers=_headers)


def chat(messages: list[dict], format: dict | None = None) -> str:
    """Send a chat completion request to the configured Ollama model.

    Reasoning models like gpt-oss sometimes emit their answer on the
    `thinking` field and leave `content` empty, especially under a strict
    JSON `format` schema, so fall back to `thinking` when `content` is blank.
    """
    response = client.chat(model=OLLAMA_MODEL, messages=messages, format=format)
    message = response.get("message", {})
    content = (message.get("content") or "").strip()
    print(f"Ollama response: {response}")
    if not content:
        content = (message.get("thinking") or "").strip()
    if not content:
        raise RuntimeError(f"Ollama returned an empty response: {response}")
    return content
