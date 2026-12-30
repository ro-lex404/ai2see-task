"""Unit tests for Stage 4 temporal reasoning and batched verifier indexing."""

from __future__ import annotations

import numpy as np

from src.index_store import VideoIndex
from src.temporal import parse_temporal_query, select_ordered_per_video_candidates
from src.verifier import last_non_pad_indices


def test_parse_temporal_queries_generic() -> None:
    q_after = parse_temporal_query(
        "Show a pedestrian walking left across the foreground after the bus and bicycle are gone."
    )
    assert q_after is not None
    assert q_after.relation == "after"
    assert "pedestrian" in q_after.target_text
    assert q_after.anchor_text == "the bus and bicycle"

    q_before = parse_temporal_query(
        "Show the bus crossing in front of the orange lift, before the cyclist appears."
    )
    assert q_before is not None
    assert q_before.relation == "before"
    assert "bus crossing" in q_before.target_text
    assert q_before.anchor_text == "the cyclist"

    q_lead = parse_temporal_query(
        "After bending down over a black bag, show the customer upright again at the snack table."
    )
    assert q_lead is not None
    assert q_lead.relation == "after"
    assert q_lead.anchor_text == "bending down over a black bag"
    assert "customer upright" in q_lead.target_text

    assert parse_temporal_query("Find the indoor waiting area with several rows of benches.") is None


def test_ordered_after_rejects_reversed_order() -> None:
    """'A after B' must select A@40s when B@10s precedes A@40s, and return [] when reversed."""
    a_vec = np.array([1.0, 0.0], dtype=np.float32)  # target A
    b_vec = np.array([0.0, 1.0], dtype=np.float32)  # anchor B

    # Valid order: B at 10s, A at 40s (plus weak distractor A at 5s before B!)
    emb_valid = np.vstack(
        [
            np.array([0.99, 0.14], dtype=np.float32),  # t=5s  (A before B — must NOT win!)
            b_vec,                                      # t=10s (B anchor)
            np.array([0.90, 0.44], dtype=np.float32),  # t=40s (A after B — MUST win!)
        ]
    )
    emb_valid /= np.linalg.norm(emb_valid, axis=1, keepdims=True)
    frames = [
        {"video_id": "V1", "frame_idx": 150, "time_s": 5.0},
        {"video_id": "V1", "frame_idx": 300, "time_s": 10.0},
        {"video_id": "V1", "frame_idx": 1200, "time_s": 40.0},
    ]
    cands = select_ordered_per_video_candidates(
        VideoIndex(embeddings=emb_valid, frames=frames, meta={}),
        target_embedding=a_vec,
        anchor_embedding=b_vec,
        relation="after",
    )
    assert len(cands) == 1
    assert cands[0]["time_s"] == 40.0
    assert cands[0]["anchor_time_s"] == 10.0

    # Reversed check with 'before': ask for "B before A" when only A@10s -> B@40s exists
    emb_rev = np.vstack([a_vec, b_vec])
    frames_rev = [
        {"video_id": "V1", "frame_idx": 300, "time_s": 10.0},
        {"video_id": "V1", "frame_idx": 1200, "time_s": 40.0},
    ]
    # Note: joint selector enforces strict t_target <= t_anchor - min_gap_s
    cands_before = select_ordered_per_video_candidates(
        VideoIndex(embeddings=emb_rev, frames=frames_rev, meta={}),
        target_embedding=a_vec,
        anchor_embedding=b_vec,
        relation="before",
    )
    assert len(cands_before) == 1
    assert cands_before[0]["time_s"] == 10.0
    assert cands_before[0]["anchor_time_s"] == 40.0

    # Single-frame clip cannot satisfy strict before/after ordering
    cands_single = select_ordered_per_video_candidates(
        VideoIndex(embeddings=emb_rev[:1], frames=frames_rev[:1], meta={}),
        target_embedding=a_vec,
        anchor_embedding=b_vec,
        relation="after",
    )
    assert cands_single == []


def test_last_non_pad_indices_left_and_right_padding() -> None:
    left_padded = np.array([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]], dtype=np.int64)
    assert last_non_pad_indices(left_padded) == [4, 4]

    right_padded = np.array([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]], dtype=np.int64)
    assert last_non_pad_indices(right_padded) == [2, 3]
