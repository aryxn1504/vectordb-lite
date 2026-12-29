"""Unit and API tests for VectorDB-Lite HNSW, SQ8 quantization, persistence, and benchmarks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.benchmark import generate_clustered_embeddings, run_benchmark
from app.distance import SQ8Quantizer, cosine_distances_batch, normalize_rows
from app.hnsw import HNSWIndex
from app.main import app


def test_sq8_quantization_preserves_cosine_ranking():
    base, queries = generate_clustered_embeddings(n_vectors=200, dim=64, n_queries=5, seed=11)
    sq8 = SQ8Quantizer().fit(base)
    codes = sq8.encode(base)
    assert codes.dtype == np.int8
    assert codes.nbytes == base.nbytes // 4

    exact = set(int(i) for i in np.argsort(cosine_distances_batch(queries[0], base))[:10])
    approx = set(int(i) for i in np.argsort(sq8.cosine_distances(queries[0], codes))[:10])
    assert len(exact & approx) >= 8


def test_hnsw_achieves_high_recall_and_persists(tmp_path: Path):
    base, queries = generate_clustered_embeddings(n_vectors=500, dim=48, n_queries=15, seed=7)
    idx = HNSWIndex(dim=48, m=16, ef_construction=64, metric="cosine")
    for i in range(len(base)):
        idx.add(base[i], doc_id=f"item-{i}", meta={"i": i})

    recalls = []
    for q in queries:
        gt = set(int(i) for i in np.argsort(cosine_distances_batch(q, base))[:10])
        hits = {h["index"] for h in idx.search(q, k=10, ef_search=48)}
        recalls.append(len(gt & hits) / 10.0)
    assert float(np.mean(recalls)) >= 0.90

    idx.save(tmp_path / "idx_store")
    loaded = HNSWIndex.load(tmp_path / "idx_store")
    assert len(loaded) == len(idx)
    assert loaded.search(queries[0], k=5)[0]["id"] == idx.search(queries[0], k=5)[0]["id"]


def test_benchmark_runner_outputs_valid_metrics():
    report = run_benchmark(n_vectors=300, dim=32, n_queries=10, k=5)
    assert len(report["results"]) == 6
    engines = [r["engine"] for r in report["results"]]
    assert "Brute-Force FP32" in engines
    assert "HNSW + SQ8 (ef=64)" in engines


def test_fastapi_endpoints():
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["vectors"] >= 600

        q = normalize_rows(np.ones(64, dtype=np.float32)).tolist()
        ins = client.post("/api/vectors", json={"id": "custom-1", "vector": q, "metadata": {"tag": "test"}})
        assert ins.status_code == 200
        assert ins.json()["id"] == "custom-1"

        srch = client.post("/api/search", json={"sample_query_idx": 0, "k": 10, "ef_search": 48})
        assert srch.status_code == 200
        body = srch.json()
        assert len(body["results"]) == 10
        assert body["recall_at_k"] >= 0.8
