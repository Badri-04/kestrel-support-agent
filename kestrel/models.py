"""Local models through Ollama. One place to change model names, context size, and retries."""
from __future__ import annotations
from functools import lru_cache

from langchain_ollama import ChatOllama

from .config import SETTINGS


@lru_cache(maxsize=None)
def chat(model: str, temperature: float = 0.0, num_predict: int | None = None) -> ChatOllama:
    kwargs = {"model": model, "base_url": SETTINGS.ollama_base_url, "temperature": temperature,
              "num_ctx": SETTINGS.num_ctx, "keep_alive": "30m"}
    if model.startswith("qwen3"):
        kwargs["reasoning"] = False          # qwen3 thinks by default; answers here must be short and direct
    if num_predict:
        kwargs["num_predict"] = num_predict
    return ChatOllama(**kwargs)


def structured(model: str, schema):
    """Typed output via Ollama's JSON-schema constrained decoding, with one retry on a bad parse."""
    return chat(model).with_structured_output(schema, method="json_schema").with_retry(stop_after_attempt=2)


def ollama_status() -> dict:
    """Which configured models are installed locally (used by the UI sidebar and the README check)."""
    import ollama
    client = ollama.Client(host=SETTINGS.ollama_base_url)
    have = {m.model for m in client.list().models}
    want = {"chat": SETTINGS.chat_model, "rewrite": SETTINGS.rewrite_model, "classifier": SETTINGS.classifier_model,
            "grader": SETTINGS.grader_model, "tools": SETTINGS.tool_model, "embeddings": SETTINGS.embed_model,
            "vision": SETTINGS.vision_model}
    norm = lambda n: n if ":" in n else n + ":latest"
    return {role: {"model": m, "installed": norm(m) in have} for role, m in want.items()}
