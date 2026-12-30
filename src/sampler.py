"""Timestamp-preserving video frame sampling utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
from PIL import Image

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


@dataclass(frozen=True)
class SampledFrame:
    """A single sampled RGB frame paired with video-relative metadata."""

    video_id: str
    frame_idx: int
    time_s: float
    image: Image.Image


def discover_videos(videos_dir: Path) -> list[Path]:
    """Return sorted video files inside ``videos_dir``."""
    if not videos_dir.exists():
        raise FileNotFoundError(f"Videos directory does not exist: {videos_dir}")
    if not videos_dir.is_dir():
        raise NotADirectoryError(f"Videos path is not a directory: {videos_dir}")

    videos = sorted(
        p for p in videos_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not videos:
        raise ValueError(
            f"No video files ({', '.join(sorted(VIDEO_EXTENSIONS))}) found in: {videos_dir}"
        )
    return videos


def get_video_info(video_path: Path) -> dict[str, float | int]:
    """Read basic metadata (fps, frame count, width, height, duration) from a video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration_s = (frame_count / fps) if fps > 0 else 0.0
        return {
            "fps": fps,
            "frame_count": frame_count,
            "width": width,
            "height": height,
            "duration_s": round(duration_s, 3),
        }
    finally:
        cap.release()


def compute_sample_step(native_fps: float, target_fps: float) -> int:
    """Compute integer frame stride corresponding to ``target_fps``."""
    if native_fps <= 0:
        raise ValueError(f"Invalid native FPS: {native_fps}")
    if target_fps <= 0:
        raise ValueError(f"target_fps must be > 0, got {target_fps}")
    return max(1, round(native_fps / target_fps))


def iter_sampled_frames(
    video_path: Path,
    target_fps: float = 1.0,
    max_frames: int | None = None,
) -> Iterator[SampledFrame]:
    """Yield uniformly sampled RGB frames using sequential ``grab()``/``retrieve()``.

    Uses ``frame_idx / native_fps`` so timestamps remain deterministic and anchored
    to the start of the supplied MP4. Converts OpenCV BGR frames to RGB PIL images.
    """
    if max_frames is not None and max_frames <= 0:
        raise ValueError(f"max_frames must be positive or None, got {max_frames}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    video_id = video_path.stem
    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS))
        if native_fps <= 0:
            raise RuntimeError(f"Could not determine FPS for video: {video_path}")
        step = compute_sample_step(native_fps, target_fps)

        frame_idx = 0
        yielded = 0
        while True:
            grabbed = cap.grab()
            if not grabbed:
                break

            if frame_idx % step == 0:
                ok, bgr_frame = cap.retrieve()
                if not ok or bgr_frame is None:
                    raise RuntimeError(
                        f"Failed to decode frame {frame_idx} from {video_path}"
                    )
                rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                time_s = round(frame_idx / native_fps, 3)
                yield SampledFrame(
                    video_id=video_id,
                    frame_idx=frame_idx,
                    time_s=time_s,
                    image=Image.fromarray(rgb_frame),
                )
                yielded += 1
                if max_frames is not None and yielded >= max_frames:
                    break

            frame_idx += 1
    finally:
        cap.release()


def extract_frame_at_time(video_path: Path, time_s: float) -> Image.Image:
    """Extract a single RGB PIL frame near ``time_s`` seconds from video start."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if native_fps <= 0:
            raise RuntimeError(f"Could not determine FPS for video: {video_path}")
        target_idx = max(0, int(round(time_s * native_fps)))
        if total_frames > 0:
            target_idx = min(target_idx, total_frames - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
        ok, bgr_frame = cap.read()
        if not ok or bgr_frame is None:
            raise RuntimeError(
                f"Failed to extract frame {target_idx} ({time_s:.3f}s) from {video_path}"
            )
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        return Image.fromarray(np.asarray(rgb_frame))
    finally:
        cap.release()
