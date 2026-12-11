"""hybrid retrieval with ACL filtering, RRF, and a cross-encoder."""
from __future__ import annotations
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Protocol
import logging

log = logging.getLogger("retrieval")

@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    acl_groups: frozenset[str]
    index_version: str

class DenseIndex(Protocol):
    model_version: str
    def search(self, vec: list[float], k: int, allowed_groups: set[str]) -> list[Chunk]: ...

class SparseIndex(Protocol):
    def search(self, query: str, k: int, allowed_groups: set[str]) -> list[Chunk]: ...

class Embedder(Protocol):
    model_version: str
    def embed(self, text: str) -> list[float]: ...

class CrossEncoder(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]: ...

def reciprocal_rank_fusion(ranked_lists: list[list[Chunk]], k: int = 60) -> list[Chunk]:
    """Fuse rankings without score calibration (Cormack et al., 2009)."""
    scores: dict[str, float] = {}
    by_id: dict[str, Chunk] = {}
    for ranked in ranked_lists:
        for rank, ch in enumerate(ranked, start=1):
            scores[ch.chunk_id] = scores.get(ch.chunk_id, 0.0) + 1.0 / (k + rank)
            by_id[ch.chunk_id] = ch
    return [by_id[cid] for cid, _ in sorted(scores.items(), key=lambda x: -x[1])]

class HybridRetriever:
    def __init__(self, dense: DenseIndex, sparse: SparseIndex, embedder: Embedder,
                 reranker: CrossEncoder, candidates: int = 100, rerank_top: int = 50):
        # Fail fast on training-serving skew: query and index must share a model.
        if embedder.model_version != dense.model_version:
            raise RuntimeError(f"embedder {embedder.model_version} != index {dense.model_version}")
        self.dense, self.sparse, self.embedder, self.reranker = dense, sparse, embedder, reranker
        self.candidates, self.rerank_top = candidates, rerank_top
        self._pool = ThreadPoolExecutor(max_workers=4)

    def _collect(self, futures: dict, timeout_s: float) -> tuple[list[list[Chunk]], list[str]]:
        lists, degraded = [], []
        for name, fut in futures.items():
            try:
                lists.append(fut.result(timeout=timeout_s))
            except (FutureTimeout, ConnectionError) as e:     # one side may fail; keep the other
                fut.cancel()
                degraded.append(name)
                log.warning("retriever %s degraded: %s", name, type(e).__name__)
        if not lists:
            raise RuntimeError("all retrievers failed")
        return lists, degraded

    def retrieve(self, query: str, user_groups: set[str], top_n: int = 8, timeout_s: float = 0.3) -> list[tuple[Chunk, float]]:
        """Run the hybrid retriever and return a list of (chunk, score) tuples."""
        # Candidate retrieval (dense and sparse in parallel, with ACL filtering)
        futures = {
            "dense": self._pool.submit(lambda: self.dense.search(self.embedder.embed(query), self.candidates, user_groups)),
            "sparse": self._pool.submit(self.sparse.search, query, self.candidates, user_groups),
        }
        ranked_lists, degraded = self._collect(futures, timeout_s)
        fused = reciprocal_rank_fusion(ranked_lists)

        # Reranking
        head = fused[:self.rerank_top]
        if not head:
            return []
        scores = self.reranker.score(query, [c.text for c in head])
        ranked = sorted(zip(head, scores), key=lambda x: -x[1])

        # Filter again by ACL groups, in case the cross-encoder reranker has promoted a chunk that the user cannot see.
        return [(c, s) for c, s in ranked if c.acl_groups & user_groups][:top_n]
    