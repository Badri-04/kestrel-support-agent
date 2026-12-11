"""Build the Chroma index from data/pdfs with Ollama embeddings (nomic-embed-text)."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kestrel.config import SETTINGS
from kestrel.ingest import build_index

if __name__ == "__main__":
    rep = build_index(SETTINGS.pdf_dir, SETTINGS.chroma_dir, SETTINGS.collection, SETTINGS.embed_model,
                      SETTINGS.ollama_base_url)
    print(json.dumps(rep, indent=2))
