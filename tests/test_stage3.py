"""Unit tests for Stage 3 negative-query rejection and per-video candidate reranking."""

from __future__ import annotations

import json

import numpy as np

from src.index_store import VideoIndex
from src.verifier import (
    apply_rejection,
    score_with_siglip_sigmoid,
    select_per_video_candidates,
)


def test_apply_rejection_schemas_found_and_not_found() -> None:
    pos = apply_rejection(
        "Q15",
        [
            {"video_id": "V1", "time_s": 4.0, "verify_score": 0.9124},
            {"video_id": "V2", "time_s": 10.0, "verify_score": 0.02},
        ],
        threshold=0.5,
    )
    assert set(pos.keys()) == {"id", "status", "video_id", "time_s", "score"}
    assert pos["status"] == "FOUND"
    assert pos["video_id"] == "V1"
    assert pos["score"] == 0.9124

    neg = apply_rejection(
        "Q16",
        [
            {"video_id": "V2", "time_s": 21.0, "verify_score": 0.1097},
            {"video_id": "V3", "time_s": 49.0, "verify_score": 0.0021},
        ],
        threshold=0.5,
    )
    assert json.loads(json.dumps(neg)) == {"id": "Q16", "status": "NOT_FOUND"}


def test_per_video_candidate_selection_and_rerank_recovery() -> None:
    """Mimics Q11: V1 dominates top-2 global hits, V4 is lower-ranked but truly matches."""
    q = np.array([1.0, 0.0], dtype=np.float32)

    def unit(x: float, y: float) -> np.ndarray:
        v = np.array([x, y], dtype=np.float32)
        return v / np.linalg.norm(v)

    embeddings = np.vstack(
        [
            unit(0.95, 0.31),  # V1@2s (distractor #1)
            unit(0.92, 0.39),  # V1@4s (distractor #2)
            unit(0.75, 0.66),  # V4@33s (true match!)
            unit(0.50, 0.87),  # V2@10s
        ]
    ).astype(np.float32)
    frames = [
        {"video_id": "V1", "frame_idx": 60, "time_s": 2.0},
        {"video_id": "V1", "frame_idx": 120, "time_s": 4.0},
        {"video_id": "V4", "frame_idx": 990, "time_s": 33.0},
        {"video_id": "V2", "frame_idx": 300, "time_s": 10.0},
    ]
    index = VideoIndex(embeddings=embeddings, frames=frames, meta={})

    cands = select_per_video_candidates(index, q, top_per_video=1, max_candidates=2)
    assert [c["video_id"] for c in cands] == ["V1", "V4"]

    # Simulated VLM scores reject V1 distractor and recover V4@33s
    scored = [
        {**cands[0], "verify_score": 0.1259},
        {**cands[1], "verify_score": 0.6077},
    ]
    ans = apply_rejection("Q11", scored, threshold=0.5)
    assert ans["status"] == "FOUND"
    assert ans["video_id"] == "V4"
    assert ans["time_s"] == 33.0


def test_siglip_sigmoid_calibration_monotonic() -> None:
    cands = [
        {"video_id": "V1", "time_s": 1.0, "score": 0.10},
        {"video_id": "V2", "time_s": 2.0, "score": 0.20},
    ]
    out = score_with_siglip_sigmoid(cands, logit_scale=4.72147, logit_bias=-16.54642)
    assert 0.0 < out[0]["verify_score"] < 0.5
    assert 0.5 < out[1]["verify_score"] < 1.0
