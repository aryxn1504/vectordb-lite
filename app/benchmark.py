"""Reproducible Recall@K vs QPS vs Memory benchmark comparing Brute-Force, SQ8, and HNSW."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from .distance import SQ8Quantizer, cosine_distances_batch, normalize_rows
from .hnsw import HNSWIndex


def generate_clustered_embeddings(
    n_vectors: int = 2000,
    dim: int = 64,
    n_clusters: int = 24,
    n_queries: int = 50,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = normalize_rows(rng.standard_normal((n_clusters, dim)).astype(np.float32))
    assign = rng.integers(0, n_clusters, size=n_vectors)
    noise = rng.standard_normal((n_vectors, dim)).astype(np.float32) * 0.28
    base = normalize_rows(centers[assign] + noise)

    q_assign = rng.integers(0, n_clusters, size=n_queries)
    q_noise = rng.standard_normal((n_queries, dim)).astype(np.float32) * 0.30
    queries = normalize_rows(centers[q_assign] + q_noise)
    return base, queries


def run_benchmark(
    n_vectors: int = 1000,
    dim: int = 64,
    n_queries: int = 40,
    k: int = 10,
) -> dict[str, Any]:
    base, queries = generate_clustered_embeddings(n_vectors=n_vectors, dim=dim, n_queries=n_queries)

    # Exact ground truth (Brute-Force FP32)
    gt_sets: list[set[int]] = []
    bf_latencies: list[float] = []
    for q in queries:
        t0 = time.perf_counter()
        dists = cosine_distances_batch(q, base)
        top_idx = np.argpartition(dists, k)[:k]
        top_idx = top_idx[np.argsort(dists[top_idx])]
        bf_latencies.append((time.perf_counter() - t0) * 1000.0)
        gt_sets.append(set(int(i) for i in top_idx))

    bf_total_s = sum(bf_latencies) / 1000.0
    results: list[dict[str, Any]] = [
        {
            "engine": "Brute-Force FP32",
            "recall_at_k": 1.0,
            "qps": round(n_queries / max(bf_total_s, 1e-6), 1),
            "p50_ms": round(float(np.percentile(bf_latencies, 50)), 3),
            "p95_ms": round(float(np.percentile(bf_latencies, 95)), 3),
            "memory_kb": round((n_vectors * dim * 4) / 1024.0, 1),
            "build_s": 0.0,
        }
    ]

    # Brute-Force SQ8 (int8)
    sq8 = SQ8Quantizer().fit(base)
    codes = sq8.encode(base)
    sq8_latencies: list[float] = []
    sq8_recalls: list[float] = []
    for qi, q in enumerate(queries):
        t0 = time.perf_counter()
        dists = sq8.cosine_distances(q, codes)
        top_idx = np.argpartition(dists, k)[:k]
        sq8_latencies.append((time.perf_counter() - t0) * 1000.0)
        hit = len(set(int(i) for i in top_idx) & gt_sets[qi]) / k
        sq8_recalls.append(hit)
    sq8_total_s = sum(sq8_latencies) / 1000.0
    results.append(
        {
            "engine": "Brute-Force SQ8 (int8)",
            "recall_at_k": round(float(np.mean(sq8_recalls)), 4),
            "qps": round(n_queries / max(sq8_total_s, 1e-6), 1),
            "p50_ms": round(float(np.percentile(sq8_latencies, 50)), 3),
            "p95_ms": round(float(np.percentile(sq8_latencies, 95)), 3),
            "memory_kb": round((n_vectors * dim) / 1024.0, 1),
            "build_s": 0.01,
        }
    )

    # Build HNSW index once
    t_build = time.perf_counter()
    hnsw = HNSWIndex(dim=dim, m=12, ef_construction=40, metric="cosine")
    for i in range(n_vectors):
        hnsw.add(base[i], doc_id=f"doc-{i}")
    build_s = round(time.perf_counter() - t_build, 2)
    mem_fp32 = hnsw.memory_bytes()["active_total_bytes"]

    for ef in (20, 48, 96):
        lats: list[float] = []
        recs: list[float] = []
        for qi, q in enumerate(queries):
            t0 = time.perf_counter()
            hits = hnsw.search(q, k=k, ef_search=ef)
            lats.append((time.perf_counter() - t0) * 1000.0)
            pred = {h["index"] for h in hits}
            recs.append(len(pred & gt_sets[qi]) / k)
        tot_s = sum(lats) / 1000.0
        results.append(
            {
                "engine": f"HNSW FP32 (ef={ef})",
                "recall_at_k": round(float(np.mean(recs)), 4),
                "qps": round(n_queries / max(tot_s, 1e-6), 1),
                "p50_ms": round(float(np.percentile(lats, 50)), 3),
                "p95_ms": round(float(np.percentile(lats, 95)), 3),
                "memory_kb": round(mem_fp32 / 1024.0, 1),
                "build_s": build_s,
            }
        )

    # HNSW + SQ8 quantized graph
    hnsw.build_sq8()
    mem_sq8 = hnsw.memory_bytes()["active_total_bytes"]
    sq_lats: list[float] = []
    sq_recs: list[float] = []
    for qi, q in enumerate(queries):
        t0 = time.perf_counter()
        hits = hnsw.search(q, k=k, ef_search=64)
        sq_lats.append((time.perf_counter() - t0) * 1000.0)
        pred = {h["index"] for h in hits}
        sq_recs.append(len(pred & gt_sets[qi]) / k)
    sq_tot_s = sum(sq_lats) / 1000.0
    results.append(
        {
            "engine": "HNSW + SQ8 (ef=64)",
            "recall_at_k": round(float(np.mean(sq_recs)), 4),
            "qps": round(n_queries / max(sq_tot_s, 1e-6), 1),
            "p50_ms": round(float(np.percentile(sq_lats, 50)), 3),
            "p95_ms": round(float(np.percentile(sq_lats, 95)), 3),
            "memory_kb": round(mem_sq8 / 1024.0, 1),
            "build_s": build_s,
        }
    )

    return {
        "n_vectors": n_vectors,
        "dim": dim,
        "n_queries": n_queries,
        "k": k,
        "results": results,
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run_benchmark(), indent=2))
