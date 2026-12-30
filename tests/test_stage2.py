"""Unit tests for Stage 2 spatial tiling and small-object retrieval failures."""

from __future__ import annotations

import numpy as np
from PIL import Image

from src.index_store import VideoIndex
from src.retriever import aggregate_frame_scores, rank_frames
from src.tiler import generate_views, parse_tile_grid


def test_parse_tile_grid_and_full_edge_coverage() -> None:
    assert parse_tile_grid("1x1") == (1, 1)
    assert parse_tile_grid("2x3") == (2, 3)

    img = Image.new("RGB", (1920, 1072), (10, 20, 30))
    views = generate_views(img, rows=2, cols=3, overlap=0.15)
    assert len(views) == 7  # 1 global + 2x3 tiles
    assert views[0].tile_id == "global"
    assert views[0].box == (0, 0, 1920, 1072)

    # Every edge pixel (all 4 corners) must appear inside at least one tile crop.
    tiles = views[1:]
    for x, y in [(0, 0), (1919, 0), (0, 1071), (1919, 1071)]:
        assert any(
            x1 <= x < x2 and y1 <= y < y2 for _, (x1, y1, x2, y2) in [(v.tile_id, v.box) for v in tiles]
        ), f"Corner {(x, y)} not covered by any tile"


def test_tiling_recovers_small_edge_object_missed_by_global_view() -> None:
    """Regression test inspired by Q08/Q11/Q12: static background dilutes global signal.

    Two frames:
      - V4@12s: moderately similar global scene (0.6), NO matching local tile (0.2)
      - V3@45s: weak global match (0.4) because static gym dominates, STRONG edge tile (0.95)
    Global-only ranking picks the distractor V4@12s; blended global + max-tile recovers V3@45s.
    """
    q = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    def unit(x: float, y: float, z: float = 0.0) -> np.ndarray:
        v = np.array([x, y, z], dtype=np.float32)
        return v / np.linalg.norm(v)

    embeddings = np.vstack(
        [
            # Distractor frame (V4@12s)
            unit(0.60, 0.80),  # global
            unit(0.20, 0.98),  # r0c0
            unit(0.25, 0.97),  # r0c1
            # Target frame (V3@45s) with small edge evidence in r0c0
            unit(0.40, 0.92),  # global (diluted by background)
            unit(0.95, 0.31),  # r0c0 (small object zoomed in!)
            unit(0.10, 0.99),  # r0c1
        ]
    ).astype(np.float32)

    frames = [
        {"video_id": "V4", "frame_idx": 360, "time_s": 12.0, "tile_id": "global"},
        {"video_id": "V4", "frame_idx": 360, "time_s": 12.0, "tile_id": "r0c0"},
        {"video_id": "V4", "frame_idx": 360, "time_s": 12.0, "tile_id": "r0c1"},
        {"video_id": "V3", "frame_idx": 1350, "time_s": 45.0, "tile_id": "global"},
        {"video_id": "V3", "frame_idx": 1350, "time_s": 45.0, "tile_id": "r0c0"},
        {"video_id": "V3", "frame_idx": 1350, "time_s": 45.0, "tile_id": "r0c1"},
    ]
    index = VideoIndex(embeddings=embeddings, frames=frames, meta={"global_weight": 0.5})

    global_only = rank_frames(index, q, top_k=2, global_weight=1.0)
    assert global_only[0]["video_id"] == "V4"  # reproduces the global-pooling failure

    blended = rank_frames(index, q, top_k=2, global_weight=0.5)
    assert blended[0]["video_id"] == "V3"
    assert blended[0]["time_s"] == 45.0
    assert blended[0]["best_tile_id"] == "r0c0"


def test_global_weight_preserves_scene_context_when_tiles_tie() -> None:
    """When two frames have equally strong local tiles, global scene context breaks the tie."""
    scores = np.array([0.30, 0.90, 0.70, 0.90], dtype=np.float32)
    frames = [
        {"video_id": "V4", "frame_idx": 0, "time_s": 0.0, "tile_id": "global"},
        {"video_id": "V4", "frame_idx": 0, "time_s": 0.0, "tile_id": "r0c0"},
        {"video_id": "V3", "frame_idx": 0, "time_s": 0.0, "tile_id": "global"},
        {"video_id": "V3", "frame_idx": 0, "time_s": 0.0, "tile_id": "r0c0"},
    ]
    ranked = aggregate_frame_scores(scores, frames, global_weight=0.5)
    assert ranked[0]["video_id"] == "V3"
