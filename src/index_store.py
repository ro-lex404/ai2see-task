"""Disk-backed embedding index (no pickle; plain NumPy + JSON)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

EMBEDDINGS_FILENAME = "embeddings.npy"
METADATA_FILENAME = "metadata.json"


@dataclass
class VideoIndex:
    """In-memory view of a saved frame embedding index."""

    embeddings: np.ndarray
    frames: list[dict[str, Any]]
    meta: dict[str, Any]


def validate_index(embeddings: np.ndarray, frames: list[dict[str, Any]]) -> None:
    """Run integrity assertions on embeddings and frame metadata."""
    if embeddings.ndim != 2:
        raise ValueError(f"Embeddings must be 2D, got shape {embeddings.shape}")
    if embeddings.shape[0] != len(frames):
        raise ValueError(
            f"Row count mismatch: {embeddings.shape[0]} embeddings vs {len(frames)} frames"
        )
    if embeddings.shape[0] == 0:
        raise ValueError("Index contains zero frames.")
    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain NaN or Inf values.")

    norms = np.linalg.norm(embeddings, axis=1)
    max_err = float(np.max(np.abs(norms - 1.0)))
    if max_err > 1e-3:
        raise ValueError(f"Embeddings are not L2-normalized (max |norm - 1| = {max_err:.6f})")


def save_index(
    out_dir: Path,
    embeddings: np.ndarray,
    frames: list[dict[str, Any]],
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Persist L2-normalized float32 embeddings and metadata JSON to ``out_dir``."""
    embeddings = np.asarray(embeddings, dtype=np.float32)
    validate_index(embeddings, frames)

    out_dir.mkdir(parents=True, exist_ok=True)
    emb_path = out_dir / EMBEDDINGS_FILENAME
    meta_path = out_dir / METADATA_FILENAME

    np.save(emb_path, embeddings)
    emb_bytes = emb_path.stat().st_size

    payload = dict(meta)
    payload["frames_processed"] = len(frames)
    payload["embedding_dim"] = int(embeddings.shape[1])
    payload["dtype"] = str(embeddings.dtype)
    payload["embeddings_bytes"] = emb_bytes
    payload["frames"] = frames

    # First write to compute metadata byte size, then record total index size.
    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    total_bytes = emb_bytes + meta_path.stat().st_size
    payload["index_size_bytes"] = total_bytes
    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    # Update final exact size in case digit count changed.
    final_bytes = emb_bytes + meta_path.stat().st_size
    if final_bytes != total_bytes:
        payload["index_size_bytes"] = final_bytes
        meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload


def load_index(index_dir: Path) -> VideoIndex:
    """Load and validate a saved index from ``index_dir``."""
    emb_path = index_dir / EMBEDDINGS_FILENAME
    meta_path = index_dir / METADATA_FILENAME
    if not emb_path.exists():
        raise FileNotFoundError(f"Missing embeddings file: {emb_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing metadata file: {meta_path}")

    embeddings = np.load(emb_path).astype(np.float32, copy=False)
    raw = json.loads(meta_path.read_text(encoding="utf-8"))
    frames = raw.pop("frames")
    validate_index(embeddings, frames)
    return VideoIndex(embeddings=embeddings, frames=frames, meta=raw)
