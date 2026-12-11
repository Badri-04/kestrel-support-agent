from __future__ import annotations
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)
except ImportError:
    pass


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default).strip()


@dataclass(frozen=True)
class Settings:
    ollama_base_url: str = field(default_factory=lambda: _env("OLLAMA_BASE_URL", "http://localhost:11434"))
    chat_model: str = field(default_factory=lambda: _env("CHAT_MODEL", "qwen2.5:3b"))
    rewrite_model: str = field(default_factory=lambda: _env("REWRITE_MODEL", "qwen2.5:3b"))
    classifier_model: str = field(default_factory=lambda: _env("CLASSIFIER_MODEL", "llama3.2:1b"))
    grader_model: str = field(default_factory=lambda: _env("GRADER_MODEL", "llama3.2:1b"))
    tool_model: str = field(default_factory=lambda: _env("TOOL_MODEL", "qwen2.5:3b"))
    embed_model: str = field(default_factory=lambda: _env("EMBED_MODEL", "nomic-embed-text:latest"))
    vision_model: str = field(default_factory=lambda: _env("VISION_MODEL", "qwen2.5vl:3b"))
    reranker: str = field(default_factory=lambda: _env("RERANKER", "cross-encoder/ms-marco-MiniLM-L6-v2"))
    num_ctx: int = field(default_factory=lambda: int(_env("NUM_CTX", "8192")))
    db_path: Path = field(default_factory=lambda: ROOT / _env("DB_PATH", "data/kestrel.db"))
    chroma_dir: Path = field(default_factory=lambda: ROOT / _env("CHROMA_DIR", "data/chroma"))
    checkpoint_db: Path = field(default_factory=lambda: ROOT / _env("CHECKPOINT_DB", "data/checkpoints.db"))
    pdf_dir: Path = ROOT / "data" / "pdfs"
    collection: str = field(default_factory=lambda: _env("CHROMA_COLLECTION", "kestrel_policies_v1"))
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "4")))
    max_rewrites: int = field(default_factory=lambda: int(_env("MAX_REWRITES", "2")))
    max_verify_retries: int = field(default_factory=lambda: int(_env("MAX_VERIFY_RETRIES", "1")))
    rerank_min: float = field(default_factory=lambda: float(_env("RERANK_MIN", "-8.5")))
    rerank_strong: float = field(default_factory=lambda: float(_env("RERANK_STRONG", "1.0")))
    retrieval_timeout_s: float = field(default_factory=lambda: float(_env("RETRIEVAL_TIMEOUT_S", "30")))
    allowed_link_domains: frozenset = frozenset({"kestrel-outfitters.example"})


SETTINGS = Settings()