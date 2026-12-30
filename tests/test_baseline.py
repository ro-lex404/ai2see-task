"""Unit tests for the Stage 1 semantic video retrieval baseline (no model downloads)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.contact_sheet import build_contact_sheet
from src.encoder import l2_normalize
from src.index_store import load_index, save_index, validate_index
from src.retriever import score_frames, search_queries
from src.sampler import compute_sample_step, iter_sampled_frames


class _FakeTextEncoder:
    """Deterministic fake text encoder mapping keywords to orthogonal unit vectors."""

    def __init__(self, mapping: dict[str, np.ndarray]) -> None:
        self._mapping = mapping

    def encode_texts(self, texts, batch_size: int = 32) -> np.ndarray:
        del batch_size
        rows = []
        for text in texts:
            matched = None
            for key, vec in self._mapping.items():
                if key in text.lower():
                    matched = vec
                    break
            if matched is None:
                matched = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
            rows.append(matched)
        return l2_normalize(np.vstack(rows))


def test_l2_normalize_unit_length() -> None:
    raw = np.array([[3.0, 4.0], [0.0, 5.0]], dtype=np.float32)
    normed = l2_normalize(raw)
    norms = np.linalg.norm(normed, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6)
    assert np.allclose(normed[0], [0.6, 0.8], atol=1e-6)


def test_index_roundtrip_and_retrieval_schema(tmp_path: Path) -> None:
    emb = np.eye(4, dtype=np.float32)
    frames = [
        {"video_id": "V1", "frame_idx": 0, "time_s": 0.0},
        {"video_id": "V1", "frame_idx": 30, "time_s": 1.0},
        {"video_id": "V2", "frame_idx": 60, "time_s": 2.0},
        {"video_id": "V2", "frame_idx": 90, "time_s": 3.0},
    ]
    meta = {"model_name": "fake", "device": "cpu", "target_fps": 1.0}

    saved = save_index(tmp_path / "idx", emb, frames, meta)
    assert saved["frames_processed"] == 4
    assert saved["embedding_dim"] == 4
    assert saved["index_size_bytes"] > 0

    loaded = load_index(tmp_path / "idx")
    assert loaded.meta["model_name"] == "fake"
    assert len(loaded.frames) == 4

    encoder = _FakeTextEncoder(
        {
            "bus": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
            "bench": np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
        }
    )
    queries = [
        {"id": "Q1", "text": "white bus passing"},
        {"id": "Q2", "text": "rows of benches"},
    ]
    answers, stats = search_queries(loaded, encoder, queries, warmup=1)

    assert len(answers) == 2
    assert stats["num_queries"] == 2
    assert answers[0] == {
        "id": "Q1",
        "status": "FOUND",
        "video_id": "V1",
        "time_s": 1.0,
        "score": 1.0,
    }
    assert answers[1] == {
        "id": "Q2",
        "status": "FOUND",
        "video_id": "V2",
        "time_s": 2.0,
        "score": 1.0,
    }
    # Ensure exact JSON round-trip with required keys
    encoded_json = json.loads(json.dumps(answers))
    for item in encoded_json:
        assert set(item.keys()) == {"id", "status", "video_id", "time_s", "score"}


def test_validate_index_rejects_unnormalized() -> None:
    bad_emb = np.array([[2.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    frames = [
        {"video_id": "V1", "frame_idx": 0, "time_s": 0.0},
        {"video_id": "V1", "frame_idx": 30, "time_s": 1.0},
    ]
    with pytest.raises(ValueError, match="not L2-normalized"):
        validate_index(bad_emb, frames)


def test_score_frames_dimension_mismatch() -> None:
    emb = np.eye(3, dtype=np.float32)
    with pytest.raises(ValueError, match="Dimension mismatch"):
        score_frames(emb, np.array([1.0, 0.0], dtype=np.float32))


def test_sampler_bgr_to_rgb_timestamps_and_contact_sheet(tmp_path: Path) -> None:
    # Create a tiny synthetic 10fps, 2s red video (OpenCV BGR = (0, 0, 255))
    video_path = tmp_path / "V9.avi"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 36)
    )
    assert writer.isOpened()
    red_bgr = np.zeros((36, 64, 3), dtype=np.uint8)
    red_bgr[:, :, 2] = 255
    for _ in range(20):
        writer.write(red_bgr)
    writer.release()

    assert compute_sample_step(30.0, 1.0) == 30
    assert compute_sample_step(10.0, 1.0) == 10

    frames = list(iter_sampled_frames(video_path, target_fps=1.0))
    assert len(frames) == 2
    assert frames[0].video_id == "V9"
    assert frames[0].time_s == 0.0
    assert frames[1].time_s == 1.0
    # Verify BGR -> RGB conversion (red channel must dominate blue channel)
    pixel = np.asarray(frames[0].image)[18, 32]
    assert int(pixel[0]) > 200 and int(pixel[2]) < 55

    cs_path = build_contact_sheet(
        answers=[
            {"id": "Q1", "status": "FOUND", "video_id": "V9", "time_s": 1.0, "score": 0.42}
        ],
        queries=[{"id": "Q1", "text": "a solid red frame test"}],
        videos_dir=tmp_path,
        out_path=tmp_path / "sheet.png",
    )
    assert cs_path.exists() and cs_path.stat().st_size > 0
