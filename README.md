# VectorDB-Lite — From-Scratch HNSW Vector Search Engine

![VectorDB-Lite Demo](assets/demo.gif)

A **Python + NumPy + FastAPI** approximate nearest-neighbor (ANN) vector search engine built from scratch — implementing **Hierarchical Navigable Small World (HNSW)** graphs with diversity-aware neighbor pruning, **symmetric `int8` scalar quantization (SQ8)** for 4x vector compression, disk persistence, and a live **Recall@K vs QPS vs Memory** benchmark dashboard.

## Architecture

- **`app/hnsw.py`:** Pure-Python/NumPy HNSW index with exponential layer decay (`mL = 1 / ln(M)`), greedy upper-layer descent, beam search (`_search_layer`), Malkov-Yashunin diversity heuristic neighbor pruning, and `.npz` + JSON persistence (`save`/`load`).
- **`app/distance.py`:** Vectorized cosine distance, L2 squared distance, and `SQ8Quantizer` symmetric `int8` per-dimension scalar quantization (`4x` memory reduction vs `float32`).
- **`app/benchmark.py`:** Reproducible harness comparing **Brute-Force FP32**, **Brute-Force SQ8 (`int8`)**, **HNSW (`ef=20/48/96`)**, and **HNSW + SQ8** on clustered normalized embeddings.
- **`app/main.py` + `frontend/index.html`:** FastAPI REST endpoints (`/api/vectors`, `/api/search`, `/api/benchmark`, `/api/stats`) and an interactive dark dashboard to tune `ef_search` and inspect live Recall@10 vs exact brute-force search.

## Measured Benchmark (`N=1,000`, `dim=64`, `k=10`, `40` queries)

| Engine | Recall@10 | QPS | p50 (ms) | Vector+Index Memory |
| --- | --- | --- | --- | --- |
| Brute-Force FP32 | `100.0%` | `5256.0` | `0.160` | `250.0 KB` |
| Brute-Force SQ8 (`int8`) | `98.75%` | `2349.6` | `0.365` | `62.5 KB` (`4x` smaller) |
| HNSW FP32 (`ef=20`) | `91.5%` | `375.1` | `2.538` | `444.6 KB` |
| HNSW FP32 (`ef=48`) | `99.0%` | `209.3` | `4.744` | `444.6 KB` |
| HNSW FP32 (`ef=96`) | `100.0%` | `121.4` | `8.034` | `444.6 KB` |
| HNSW + SQ8 (`ef=64`) | `98.5%` | `86.6` | `11.349` | `257.1 KB` |

*(Note: On `N=1,000` in Python, vectorized C-level BLAS brute-force outperforms Python graph traversal on raw QPS; HNSW demonstrates `O(log N)` scaling + `ef_search` recall tuning `91.5% → 100.0%` while SQ8 cuts vector storage `4x`.)*

## Run Locally

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8004
```

Run tests or CLI benchmark:

```bash
pytest -v
python -m app.benchmark
```
