"""FastAPI service for VectorDB-Lite HNSW vector search & benchmarking."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from .benchmark import generate_clustered_embeddings, run_benchmark
from .config import DEFAULT_DIM, DEFAULT_EF_CONSTRUCTION, DEFAULT_EF_SEARCH, DEFAULT_M, FRONTEND_PATH
from .distance import cosine_distances_batch
from .hnsw import HNSWIndex

app = FastAPI(
    title="VectorDB-Lite — HNSW Vector Search Engine",
    description="From-scratch Hierarchical Navigable Small World (HNSW) index with SQ8 int8 quantization and Recall@K vs QPS benchmarking.",
    version="1.0.0",
)

# Pre-seed an interactive 600-vector clustered index on startup for immediate live querying
_index = HNSWIndex(dim=DEFAULT_DIM, m=12, ef_construction=40, metric="cosine")
_seed_vecs, _seed_queries = generate_clustered_embeddings(n_vectors=600, dim=DEFAULT_DIM, n_queries=10, seed=42)
for _i in range(len(_seed_vecs)):
    _index.add(_seed_vecs[_i], doc_id=f"vec-{_i}", meta={"cluster_hint": int(_i % 24)})


class UpsertRequest(BaseModel):
    id: str | None = None
    vector: list[float]
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchRequest(BaseModel):
    vector: list[float] | None = None
    sample_query_idx: int | None = None
    k: int = Field(default=10, ge=1, le=50)
    ef_search: int = Field(default=DEFAULT_EF_SEARCH, ge=1, le=256)
    compare_exact: bool = True


class BenchmarkRequest(BaseModel):
    n_vectors: int = Field(default=1000, ge=200, le=8000)
    dim: int = Field(default=DEFAULT_DIM, ge=16, le=256)
    n_queries: int = Field(default=40, ge=10, le=200)
    k: int = Field(default=10, ge=1, le=25)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_ui():
    if FRONTEND_PATH.exists():
        return FileResponse(FRONTEND_PATH)
    return HTMLResponse("<h1>VectorDB-Lite API running. Visit /docs</h1>")


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "vectors": len(_index),
        "dim": _index.dim,
        "m": _index.m,
        "ef_construction": _index.ef_construction,
        "max_level": _index.max_level,
        "quantized_sq8": _index.quantize_sq8,
    }


@app.get("/api/stats")
def stats() -> dict[str, Any]:
    mem = _index.memory_bytes()
    layer_sizes = {str(lvl): len(nodes) for lvl, nodes in enumerate(_index.graphs)}
    return {
        "vectors": len(_index),
        "dim": _index.dim,
        "m": _index.m,
        "max_level": _index.max_level,
        "layer_node_counts": layer_sizes,
        "memory": mem,
    }


@app.post("/api/vectors")
def upsert_vector(req: UpsertRequest) -> dict[str, Any]:
    if len(req.vector) != _index.dim:
        raise HTTPException(status_code=400, detail=f"Vector must have dimension {_index.dim}.")
    idx = _index.add(req.vector, doc_id=req.id, meta=req.metadata)
    return {"inserted_index": idx, "id": _index.ids[idx], "total_vectors": len(_index)}


@app.post("/api/search")
def search_vectors(req: SearchRequest) -> dict[str, Any]:
    if req.vector is not None:
        if len(req.vector) != _index.dim:
            raise HTTPException(status_code=400, detail=f"Query must have dimension {_index.dim}.")
        q = np.asarray(req.vector, dtype=np.float32)
    else:
        q_idx = (req.sample_query_idx or 0) % len(_seed_queries)
        q = _seed_queries[q_idx]

    t0 = time.perf_counter()
    hnsw_hits = _index.search(q, k=req.k, ef_search=req.ef_search)
    hnsw_ms = (time.perf_counter() - t0) * 1000.0

    resp: dict[str, Any] = {
        "k": req.k,
        "ef_search": req.ef_search,
        "hnsw_latency_ms": round(hnsw_ms, 3),
        "results": hnsw_hits,
    }

    if req.compare_exact and len(_index) >= req.k:
        mat = np.vstack(_index.vectors)
        t1 = time.perf_counter()
        dists = cosine_distances_batch(q, mat)
        top_idx = np.argpartition(dists, req.k)[: req.k]
        top_idx = top_idx[np.argsort(dists[top_idx])]
        exact_ms = (time.perf_counter() - t1) * 1000.0
        exact_set = {int(i) for i in top_idx}
        hnsw_set = {h["index"] for h in hnsw_hits}
        resp["exact_latency_ms"] = round(exact_ms, 3)
        resp["recall_at_k"] = round(len(exact_set & hnsw_set) / req.k, 4)
        resp["exact_ids"] = [_index.ids[int(i)] for i in top_idx]

    return resp


@app.post("/api/benchmark")
def benchmark_endpoint(req: BenchmarkRequest) -> dict[str, Any]:
    return run_benchmark(n_vectors=req.n_vectors, dim=req.dim, n_queries=req.n_queries, k=req.k)
