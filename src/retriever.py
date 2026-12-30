"""Exact cosine-similarity video retrieval over flat or multi-view (tiled) indexes."""

from __future__ import annotations

import statistics
import time
from typing import Any, Protocol, Sequence

import numpy as np

from src.encoder import l2_normalize
from src.index_store import VideoIndex


class TextEncoder(Protocol):
    """Minimal interface for text encoders (enables unit testing with fakes)."""

    def encode_texts(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        ...


def score_frames(frame_embeddings: np.ndarray, query_embedding: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between unit-norm view embeddings ``[N, D]`` and query ``[D]``.

    Using exact BLAS matrix-vector multiply rather than an approximate index avoids
    recall loss and ANN overhead on collections of hundreds to tens of thousands of views.
    """
    q = l2_normalize(query_embedding)[0]
    if frame_embeddings.shape[1] != q.shape[0]:
        raise ValueError(
            f"Dimension mismatch: index dim={frame_embeddings.shape[1]} vs query dim={q.shape[0]}"
        )
    return frame_embeddings @ q


def aggregate_frame_scores(
    view_scores: np.ndarray,
    frames_meta: Sequence[dict[str, Any]],
    global_weight: float = 0.5,
) -> list[dict[str, Any]]:
    """Aggregate view-level scores into one ranked score per unique ``(video_id, frame_idx)``.

    - For flat single-view indexes (no tiles), returns the ``global`` score directly.
    - For multi-view indexes (``global`` + spatial tiles), combines:
        ``score = global_weight * global_score + (1 - global_weight) * max_tile_score``
      so local small-object evidence boosts the frame without discarding scene context.
    """
    if not (0.0 <= global_weight <= 1.0):
        raise ValueError(f"global_weight must be in [0.0, 1.0], got {global_weight}")

    grouped: dict[tuple[str, int], dict[str, Any]] = {}
    for row_idx, meta in enumerate(frames_meta):
        key = (str(meta["video_id"]), int(meta["frame_idx"]))
        entry = grouped.get(key)
        if entry is None:
            entry = {
                "video_id": str(meta["video_id"]),
                "frame_idx": int(meta["frame_idx"]),
                "time_s": float(meta["time_s"]),
                "global_score": None,
                "max_tile_score": None,
                "best_tile_id": "global",
            }
            grouped[key] = entry

        tile_id = str(meta.get("tile_id", "global"))
        s = float(view_scores[row_idx])
        if tile_id == "global":
            entry["global_score"] = s
        else:
            if entry["max_tile_score"] is None or s > entry["max_tile_score"]:
                entry["max_tile_score"] = s
                entry["best_tile_id"] = tile_id

    results: list[dict[str, Any]] = []
    for entry in grouped.values():
        g_score = entry["global_score"]
        t_score = entry["max_tile_score"]
        if g_score is not None and t_score is not None:
            combined = global_weight * g_score + (1.0 - global_weight) * t_score
        elif g_score is not None:
            combined = g_score
        else:
            combined = float(t_score)
        entry["score"] = float(np.clip(combined, -1.0, 1.0))
        results.append(entry)

    results.sort(key=lambda r: r["score"], reverse=True)
    return results


def rank_frames(
    index: VideoIndex,
    query_embedding: np.ndarray,
    top_k: int = 5,
    global_weight: float | None = None,
) -> list[dict[str, Any]]:
    """Return top-``k`` frame candidates with global/tile score breakdown."""
    if global_weight is None:
        global_weight = float(index.meta.get("global_weight", 0.5))
    view_scores = score_frames(index.embeddings, query_embedding)
    ranked = aggregate_frame_scores(view_scores, index.frames, global_weight=global_weight)
    return ranked[:top_k]


def search_queries(
    index: VideoIndex,
    encoder: TextEncoder,
    queries: Sequence[dict[str, str]],
    warmup: int = 1,
    global_weight: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run top-1 semantic retrieval for each query and measure warm query latency.

    Returns ``(answers, stats)`` where ``answers`` conforms to the assessment JSON schema:
    ``[{"id": ..., "status": "FOUND", "video_id": ..., "time_s": ..., "score": ...}]``.
    """
    if global_weight is None:
        global_weight = float(index.meta.get("global_weight", 0.5))

    if not queries:
        return [], {
            "num_queries": 0,
            "global_weight": global_weight,
            "cold_query_ms": 0.0,
            "warm_latencies_ms": [],
            "warm_mean_ms": 0.0,
            "warm_median_ms": 0.0,
            "warm_p95_ms": 0.0,
        }

    # Optional warm-up pass so first-query JIT/cache initialization isn't mixed into timing.
    cold_ms = 0.0
    if warmup > 0:
        t0 = time.perf_counter()
        warm_vec = encoder.encode_texts([queries[0]["text"]])
        _ = rank_frames(index, warm_vec[0], top_k=1, global_weight=global_weight)
        cold_ms = (time.perf_counter() - t0) * 1000.0
        for _ in range(warmup - 1):
            w_vec = encoder.encode_texts([queries[0]["text"]])
            _ = rank_frames(index, w_vec[0], top_k=1, global_weight=global_weight)

    answers: list[dict[str, Any]] = []
    latencies_ms: list[float] = []

    for q in queries:
        if "id" not in q or "text" not in q:
            raise ValueError(f"Each query must contain 'id' and 'text', got: {q!r}")

        t0 = time.perf_counter()
        q_emb = encoder.encode_texts([q["text"]])[0]
        best = rank_frames(index, q_emb, top_k=1, global_weight=global_weight)[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(round(elapsed_ms, 3))

        answers.append(
            {
                "id": q["id"],
                "status": "FOUND",
                "video_id": best["video_id"],
                "time_s": round(float(best["time_s"]), 3),
                "score": round(float(best["score"]), 4),
            }
        )

    sorted_lat = sorted(latencies_ms)
    p95_idx = min(len(sorted_lat) - 1, int(round(0.95 * (len(sorted_lat) - 1))))
    stats = {
        "num_queries": len(queries),
        "global_weight": global_weight,
        "cold_query_ms": round(cold_ms, 3),
        "warm_latencies_ms": latencies_ms,
        "warm_mean_ms": round(statistics.mean(latencies_ms), 3),
        "warm_median_ms": round(statistics.median(latencies_ms), 3),
        "warm_p95_ms": round(sorted_lat[p95_idx], 3),
    }
    return answers, stats
