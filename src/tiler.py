"""Spatial tiling utilities for small-object and edge-aware frame indexing."""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image


@dataclass(frozen=True)
class FrameView:
    """A full-frame or cropped spatial view derived from a single video frame."""

    tile_id: str
    box: tuple[int, int, int, int]  # (x1, y1, x2, y2) in source frame pixels
    image: Image.Image


def parse_tile_grid(spec: str) -> tuple[int, int]:
    """Parse ``'<rows>x<cols>'`` (e.g. ``'1x1'``, ``'2x2'``, ``'2x3'``)."""
    raw = spec.strip().lower()
    if "x" not in raw:
        raise ValueError(f"Tile grid must be '<rows>x<cols>', got {spec!r}")
    parts = raw.split("x", maxsplit=1)
    try:
        rows, cols = int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise ValueError(f"Tile grid dimensions must be integers, got {spec!r}") from exc
    if rows < 1 or cols < 1:
        raise ValueError(f"Tile grid dimensions must be >= 1, got {spec!r}")
    return rows, cols


def _compute_spans(length: int, count: int, overlap: float) -> list[tuple[int, int]]:
    """Compute ``count`` overlapping integer ``[start, end)`` spans covering ``[0, length)``."""
    if count == 1:
        return [(0, length)]
    if not (0.0 <= overlap < 0.5):
        raise ValueError(f"overlap must be in [0.0, 0.5), got {overlap}")

    # Each span has size S; adjacent spans advance by stride = S * (1 - overlap).
    # Total span: (count - 1) * stride + S = length  =>  S = length / (1 + (count - 1) * (1 - overlap))
    span_f = length / (1.0 + (count - 1) * (1.0 - overlap))
    span = min(length, max(1, int(round(span_f))))
    stride = (length - span) / (count - 1)

    spans: list[tuple[int, int]] = []
    for idx in range(count):
        if idx == count - 1:
            end = length
            start = max(0, end - span)
        else:
            start = int(round(idx * stride))
            end = min(length, start + span)
        spans.append((start, end))
    return spans


def generate_views(
    image: Image.Image,
    rows: int = 1,
    cols: int = 1,
    overlap: float = 0.15,
) -> list[FrameView]:
    """Return full-frame ``global`` view plus optional overlapping ``rows x cols`` tiles.

    Always preserves full edges in the tiled views so small off-center objects
    (e.g. edge tables, hallway figures, distant hydrants) are never discarded by
    center-cropping.
    """
    w, h = image.size
    views = [FrameView(tile_id="global", box=(0, 0, w, h), image=image)]
    if rows == 1 and cols == 1:
        return views

    y_spans = _compute_spans(h, rows, overlap)
    x_spans = _compute_spans(w, cols, overlap)
    for r, (y1, y2) in enumerate(y_spans):
        for c, (x1, x2) in enumerate(x_spans):
            crop = image.crop((x1, y1, x2, y2))
            views.append(
                FrameView(
                    tile_id=f"r{r}c{c}",
                    box=(x1, y1, x2, y2),
                    image=crop,
                )
            )
    return views
