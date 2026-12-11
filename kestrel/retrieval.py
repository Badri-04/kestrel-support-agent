"""Hybrid retrieval for the case study.

`HybridRetriever` (dense + BM25 in parallel, reciprocal rank fusion, 
cross-encoder rerank, ACL filter inside and after search).
Four adapters are provided for the protocols it asks for:
Chroma (DenseIndex), BM25 (SparseIndex), Ollama embeddings (Embedder), and a
sentence-transformers cross-encoder (CrossEncoder).
"""
from __future__ import annotations
from pathlib import Path
import re
from functools import lru_cache

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.hybrid_retrieval import Chunk, HybridRetriever, reciprocal_rank_fusion

from kestrel.config import SETTINGS

TOKEN = re.compile(r"[a-z0-9]+")
STOP = frozenset("a an and are as at be by can do does for from how i if in is it my of on or the to was what when "
                 "where which will with you your".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


def _to_chunk(cid: str, text: str, meta: dict, version: str) -> Chunk:
    return Chunk(chunk_id=cid, doc_id=meta["doc_id"], text=text,
                 acl_groups=frozenset(meta.get("acl", "public").split(",")), index_version=version)


class ChromaDense:
    """DenseIndex over a persistent Chroma collection."""

    def __init__(self, collection):
        self.col = collection
        self.model_version = collection.metadata["embed_model"]
        self.version = collection.metadata.get("index_version", collection.name)

    def search(self, vec: list[float], k: int, allowed_groups: set[str]) -> list[Chunk]:
        k = min(k, self.col.count())
        res = self.col.query(query_embeddings=[vec], n_results=k,
                             where={"acl": {"$in": sorted(allowed_groups)}})  # ACL pre-filter in the index
        return [_to_chunk(i, d, m, self.version)
                for i, d, m in zip(res["ids"][0], res["documents"][0], res["metadatas"][0])]


class BM25Sparse:
    """SparseIndex: BM25 over the same chunks as the dense index (one source of truth)."""

    def __init__(self, collection):
        from rank_bm25 import BM25Okapi
        data = collection.get(include=["documents", "metadatas"])
        version = collection.metadata.get("index_version", collection.name)
        self.chunks = [_to_chunk(i, d, m, version) for i, d, m in zip(data["ids"], data["documents"], data["metadatas"])]
        self.bm25 = BM25Okapi([tokenize(c.text) for c in self.chunks])

    def search(self, query: str, k: int, allowed_groups: set[str]) -> list[Chunk]:
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(self.chunks)), key=lambda i: -scores[i])
        return [self.chunks[i] for i in order if scores[i] > 0 and self.chunks[i].acl_groups & allowed_groups][:k]


class OllamaEmbedder:
    def __init__(self, model: str, base_url: str):
        from langchain_ollama import OllamaEmbeddings
        self.emb = OllamaEmbeddings(model=model, base_url=base_url)
        self.model_version = model

    def embed(self, text: str) -> list[float]:
        return self.emb.embed_query(f"search_query: {text}")   # nomic query prefix


class STCrossEncoder:
    """CrossEncoder reranker using sentence-transformers."""

    def __init__(self, name: str):
        from sentence_transformers import CrossEncoder
        self.name = name
        self._m = CrossEncoder(name)

    def score(self, query: str, passages: list[str]) -> list[float]:
        return [float(s) for s in self._m.predict([(query, p) for p in passages])]


class NoRerank:
    """Used only when RERANKER=none: keeps the fused order (scores are 1/rank)."""
    name = "none (RRF order)"

    def score(self, query: str, passages: list[str]) -> list[float]:
        return [1.0 / (i + 1) for i in range(len(passages))]


@lru_cache(maxsize=1)
def get_retriever() -> HybridRetriever:
    import chromadb
    client = chromadb.PersistentClient(path=str(SETTINGS.chroma_dir))
    col = client.get_collection(SETTINGS.collection)
    reranker = NoRerank() if SETTINGS.reranker.lower() == "none" else STCrossEncoder(SETTINGS.reranker)
    r = HybridRetriever(ChromaDense(col), BM25Sparse(col), OllamaEmbedder(SETTINGS.embed_model, SETTINGS.ollama_base_url),
                        reranker, candidates=20, rerank_top=12)
    r.reranker_name = getattr(reranker, "name", SETTINGS.reranker)
    r.metadata = {i: m for i, m in zip(*[col.get(include=["metadatas"])[k] for k in ("ids", "metadatas")])}
    return r


def search(query: str, groups: set[str] | None = None, top_n: int | None = None) -> list[dict]:
    """Search the Kestrel collection with ACL filtering and optional top-N truncation."""
    r = get_retriever()
    hits = r.retrieve(query, groups or {"public"}, top_n=top_n or SETTINGS.top_k,
                        timeout_s=SETTINGS.retrieval_timeout_s)
    out = []
    for rank, (c, score) in enumerate(hits, start=1):
        m = r.metadata.get(c.chunk_id, {})
        out.append({"chunk_id": c.chunk_id, "text": c.text, "rerank_score": round(score, 3), "rank": rank,
                    "title": m.get("title"), "section": m.get("section"), "page": m.get("page"),
                    "source_file": m.get("source_file")})
    return out

if __name__ == "__main__":
    import json
    print(json.dumps(search("What is the purpose of Kestrel?", {"public"}), indent=2))