"""From-scratch Hierarchical Navigable Small World (HNSW) approximate nearest-neighbor index."""

from __future__ import annotations

import heapq
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np

from .distance import SQ8Quantizer, normalize_rows


class HNSWIndex:
    """Pure-Python/NumPy HNSW index supporting cosine distance and optional SQ8 quantization."""

    def __init__(
        self,
        dim: int,
        m: int = 16,
        ef_construction: int = 64,
        metric: str = "cosine",
        quantize_sq8: bool = False,
        seed: int = 42,
    ) -> None:
        self.dim = dim
        self.m = max(4, m)
        self.m_max0 = self.m * 2
        self.ef_construction = max(self.m, ef_construction)
        self.metric = metric
        self.quantize_sq8 = quantize_sq8
        self.ml = 1.0 / math.log(self.m)
        self.rng = random.Random(seed)

        self.vectors: list[np.ndarray] = []
        self._mat: np.ndarray | None = None
        self._mat_dirty: bool = False
        self.codes: list[np.ndarray] = []
        self.sq8: SQ8Quantizer | None = None
        self.ids: list[str] = []
        self.metadata: list[dict[str, Any]] = []
        self.levels: list[int] = []
        # graphs[level][node_idx] -> list[neighbor_idx]
        self.graphs: list[dict[int, list[int]]] = []
        self.entry_point: int | None = None
        self.max_level: int = -1

    def __len__(self) -> int:
        return len(self.vectors)

    def _random_level(self) -> int:
        r = max(self.rng.random(), 1e-12)
        return int(-math.log(r) * self.ml)

    def _dists_batch(self, q: np.ndarray, indices: list[int]) -> list[float]:
        if not indices:
            return []
        if self.quantize_sq8 and self.sq8 is not None:
            sub = np.vstack([self.codes[i] for i in indices]).astype(np.float32) * self.sq8.scales
        else:
            if self._mat is None or self._mat_dirty:
                self._mat = np.vstack(self.vectors)
                self._mat_dirty = False
            sub = self._mat[indices]
        if self.metric == "l2":
            diff = sub - q
            return np.sum(diff * diff, axis=1, dtype=np.float32).tolist()
        return (1.0 - (sub @ q)).astype(np.float32).tolist()

    def _dist(self, q: np.ndarray, idx: int) -> float:
        if self.quantize_sq8 and self.sq8 is not None and idx < len(self.codes):
            v = self.codes[idx].astype(np.float32) * self.sq8.scales
        else:
            v = self.vectors[idx]
        if self.metric == "l2":
            diff = v - q
            return float(np.dot(diff, diff))
        return float(1.0 - np.dot(v, q))

    def _ensure_levels(self, target_level: int) -> None:
        while len(self.graphs) <= target_level:
            self.graphs.append({})

    def _search_layer(
        self,
        q: np.ndarray,
        entry: int,
        ef: int,
        level: int,
    ) -> list[tuple[float, int]]:
        """Greedy beam search on a single HNSW layer returning sorted (dist, node_idx)."""
        visited = {entry}
        d0 = self._dist(q, entry)
        # candidates: min-heap (dist, idx); results: max-heap (-dist, idx)
        candidates: list[tuple[float, int]] = [(d0, entry)]
        results: list[tuple[float, int]] = [(-d0, entry)]

        layer_graph = self.graphs[level]
        while candidates:
            c_dist, c_idx = heapq.heappop(candidates)
            worst_dist = -results[0][0]
            if c_dist > worst_dist and len(results) >= ef:
                break

            unvisited = [nb for nb in layer_graph.get(c_idx, ()) if nb not in visited]
            if not unvisited:
                continue
            visited.update(unvisited)
            nb_dists = self._dists_batch(q, unvisited)
            for nb, nb_dist in zip(unvisited, nb_dists):
                if len(results) < ef or nb_dist < -results[0][0]:
                    heapq.heappush(candidates, (nb_dist, nb))
                    heapq.heappush(results, (-nb_dist, nb))
                    if len(results) > ef:
                        heapq.heappop(results)

        out = [(-neg_d, idx) for neg_d, idx in results]
        out.sort(key=lambda x: x[0])
        return out

    def _select_neighbors_heuristic(
        self,
        candidates: list[tuple[float, int]],
        m_limit: int,
    ) -> list[int]:
        """Diversity-aware neighbor selection (Malkov & Yashunin Algorithm 4)."""
        selected: list[int] = []
        for dist_to_q, cand_idx in candidates:
            if len(selected) >= m_limit:
                break
            cand_vec = self.vectors[cand_idx]
            good = True
            for sel_idx in selected:
                if self.metric == "l2":
                    diff = cand_vec - self.vectors[sel_idx]
                    d_inter = float(np.dot(diff, diff))
                else:
                    d_inter = float(1.0 - np.dot(cand_vec, self.vectors[sel_idx]))
                if d_inter < dist_to_q:
                    good = False
                    break
            if good:
                selected.append(cand_idx)

        if len(selected) < m_limit:
            chosen = set(selected)
            for _, cand_idx in candidates:
                if cand_idx not in chosen:
                    selected.append(cand_idx)
                    chosen.add(cand_idx)
                    if len(selected) >= m_limit:
                        break
        return selected

    def add(
        self,
        vector: np.ndarray | list[float],
        doc_id: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> int:
        vec = np.asarray(vector, dtype=np.float32)
        if vec.shape != (self.dim,):
            raise ValueError(f"Expected vector of dim {self.dim}, got {vec.shape}")
        if self.metric == "cosine":
            vec = normalize_rows(vec)

        idx = len(self.vectors)
        lvl = self._random_level()
        self.vectors.append(vec)
        self._mat_dirty = True
        self.ids.append(doc_id or f"vec-{idx}")
        self.metadata.append(meta or {})
        self.levels.append(lvl)
        self._ensure_levels(lvl)
        for l_i in range(lvl + 1):
            self.graphs[l_i][idx] = []

        if self.entry_point is None:
            self.entry_point = idx
            self.max_level = lvl
            return idx

        curr = self.entry_point
        curr_dist = self._dist(vec, curr)

        # Phase 1: greedy descent from top layer down to lvl + 1
        for l_i in range(self.max_level, lvl, -1):
            changed = True
            while changed:
                changed = False
                for nb in self.graphs[l_i].get(curr, ()):
                    d = self._dist(vec, nb)
                    if d < curr_dist:
                        curr_dist = d
                        curr = nb
                        changed = True

        # Phase 2: bidirectional search & connect on layers [min(lvl, max_level) .. 0]
        for l_i in range(min(lvl, self.max_level), -1, -1):
            cands = self._search_layer(vec, curr, self.ef_construction, l_i)
            m_limit = self.m_max0 if l_i == 0 else self.m
            neighbors = self._select_neighbors_heuristic(cands, m_limit)
            self.graphs[l_i][idx] = neighbors

            for nb in neighbors:
                nb_conns = self.graphs[l_i].setdefault(nb, [])
                if idx not in nb_conns:
                    nb_conns.append(idx)
                if len(nb_conns) > m_limit:
                    nb_vec = self.vectors[nb]
                    rescored = sorted(
                        (
                            (
                                float(1.0 - np.dot(self.vectors[c], nb_vec))
                                if self.metric == "cosine"
                                else float(np.sum((self.vectors[c] - nb_vec) ** 2)),
                                c,
                            )
                            for c in nb_conns
                        ),
                        key=lambda x: x[0],
                    )
                    self.graphs[l_i][nb] = self._select_neighbors_heuristic(rescored, m_limit)

            if cands:
                curr = cands[0][1]

        if lvl > self.max_level:
            self.max_level = lvl
            self.entry_point = idx
        return idx

    def build_sq8(self) -> None:
        if not self.vectors:
            return
        mat = np.vstack(self.vectors)
        self.sq8 = SQ8Quantizer().fit(mat)
        encoded = self.sq8.encode(mat)
        self.codes = [encoded[i] for i in range(len(encoded))]
        self.quantize_sq8 = True

    def search(
        self,
        query: np.ndarray | list[float],
        k: int = 10,
        ef_search: int = 48,
    ) -> list[dict[str, Any]]:
        if self.entry_point is None or len(self.vectors) == 0:
            return []
        q = np.asarray(query, dtype=np.float32)
        if q.shape != (self.dim,):
            raise ValueError(f"Expected query of dim {self.dim}, got {q.shape}")
        if self.metric == "cosine":
            q = normalize_rows(q)

        curr = self.entry_point
        curr_dist = self._dist(q, curr)
        for l_i in range(self.max_level, 0, -1):
            changed = True
            while changed:
                changed = False
                for nb in self.graphs[l_i].get(curr, ()):
                    d = self._dist(q, nb)
                    if d < curr_dist:
                        curr_dist = d
                        curr = nb
                        changed = True

        ef = max(k, ef_search)
        cands = self._search_layer(q, curr, ef, 0)
        return [
            {
                "id": self.ids[idx],
                "index": idx,
                "distance": round(dist, 6),
                "score": round(max(0.0, 1.0 - dist) if self.metric == "cosine" else 1.0 / (1.0 + dist), 6),
                "metadata": self.metadata[idx],
            }
            for dist, idx in cands[:k]
        ]

    def memory_bytes(self) -> dict[str, int]:
        n = len(self.vectors)
        vec_bytes = n * self.dim * 4
        sq8_bytes = n * self.dim if self.quantize_sq8 and self.codes else 0
        edge_count = sum(len(nbs) for layer in self.graphs for nbs in layer.values())
        graph_bytes = edge_count * 8
        return {
            "fp32_vectors_bytes": vec_bytes,
            "sq8_vectors_bytes": sq8_bytes,
            "graph_bytes": graph_bytes,
            "active_total_bytes": (sq8_bytes if sq8_bytes else vec_bytes) + graph_bytes,
        }

    def save(self, directory: str | Path) -> None:
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        mat = np.vstack(self.vectors) if self.vectors else np.empty((0, self.dim), dtype=np.float32)
        np.savez_compressed(out_dir / "vectors.npz", vectors=mat)
        state = {
            "dim": self.dim,
            "m": self.m,
            "ef_construction": self.ef_construction,
            "metric": self.metric,
            "entry_point": self.entry_point,
            "max_level": self.max_level,
            "ids": self.ids,
            "metadata": self.metadata,
            "levels": self.levels,
            "graphs": [{str(k): v for k, v in layer.items()} for layer in self.graphs],
        }
        (out_dir / "index.json").write_text(json.dumps(state), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> "HNSWIndex":
        in_dir = Path(directory)
        state = json.loads((in_dir / "index.json").read_text(encoding="utf-8"))
        mat = np.load(in_dir / "vectors.npz")["vectors"]
        inst = cls(
            dim=state["dim"],
            m=state["m"],
            ef_construction=state["ef_construction"],
            metric=state["metric"],
        )
        inst.vectors = [mat[i] for i in range(len(mat))]
        inst.ids = state["ids"]
        inst.metadata = state["metadata"]
        inst.levels = state["levels"]
        inst.entry_point = state["entry_point"]
        inst.max_level = state["max_level"]
        inst.graphs = [{int(k): v for k, v in layer.items()} for layer in state["graphs"]]
        return inst
