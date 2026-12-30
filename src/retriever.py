"""Exact cosine-similarity video retrieval over a saved embedding index."""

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
    """Compute cosine similarity between unit-norm frames ``[N, D]`` and query ``[D]``.

    Using exact BLAS matrix-vector multiply rather than an approximate index avoids
    recall loss and ANN overhead on collections of hundreds to tens of thousands of frames.
    """
    q = l2_normalize(query_embedding)[0]
    if frame_embeddings.shape[1] != q.shape[0]:
        raise ValueError(
            f"Dimension mismatch: index dim={frame_embeddings.shape[1]} vs query dim={q.shape[0]}"
        )
    return frame_embeddings @ q


def search_queries(
    index: VideoIndex,
    encoder: TextEncoder,
    queries: Sequence[dict[str, str]],
    warmup: int = 1,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run top-1 semantic retrieval for each query and measure warm query latency.

    Returns ``(answers, stats)`` where ``answers`` conforms to the assessment JSON schema:
    ``[{"id": ..., "status": "FOUND", "video_id": ..., "time_s": ..., "score": ...}]``.
    """
    if not queries:
        return [], {
            "num_queries": 0,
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
        _ = score_frames(index.embeddings, warm_vec[0])
        cold_ms = (time.perf_counter() - t0) * 1000.0
        for _ in range(warmup - 1):
            w_vec = encoder.encode_texts([queries[0]["text"]])
            _ = score_frames(index.embeddings, w_vec[0])

    answers: list[dict[str, Any]] = []
    latencies_ms: list[float] = []

    for q in queries:
        if "id" not in q or "text" not in q:
            raise ValueError(f"Each query must contain 'id' and 'text', got: {q!r}")

        t0 = time.perf_counter()
        q_emb = encoder.encode_texts([q["text"]])[0]
        scores = score_frames(index.embeddings, q_emb)
        best_idx = int(np.argmax(scores))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(round(elapsed_ms, 3))

        best_frame = index.frames[best_idx]
        best_score = float(np.clip(scores[best_idx], -1.0, 1.0))
        answers.append(
            {
                "id": q["id"],
                "status": "FOUND",
                "video_id": best_frame["video_id"],
                "time_s": round(float(best_frame["time_s"]), 3),
                "score": round(best_score, 4),
            }
        )

    sorted_lat = sorted(latencies_ms)
    p95_idx = min(len(sorted_lat) - 1, int(round(0.95 * (len(sorted_lat) - 1))))
    stats = {
        "num_queries": len(queries),
        "cold_query_ms": round(cold_ms, 3),
        "warm_latencies_ms": latencies_ms,
        "warm_mean_ms": round(statistics.mean(latencies_ms), 3),
        "warm_median_ms": round(statistics.median(latencies_ms), 3),
        "warm_p95_ms": round(sorted_lat[p95_idx], 3),
    }
    return answers, stats
