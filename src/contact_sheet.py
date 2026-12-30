"""Contact sheet generator for visual verification of retrieved moments."""

from __future__ import annotations

import math
import textwrap
from pathlib import Path
from typing import Any, Sequence

from PIL import Image, ImageDraw, ImageFont

from src.sampler import VIDEO_EXTENSIONS, extract_frame_at_time


def _find_video_file(videos_dir: Path, video_id: str) -> Path:
    for ext in sorted(VIDEO_EXTENSIONS):
        candidate = videos_dir / f"{video_id}{ext}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not find video file for '{video_id}' in {videos_dir}")


def _load_font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSans.ttf", "arial.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def build_contact_sheet(
    answers: Sequence[dict[str, Any]],
    queries: Sequence[dict[str, str]],
    videos_dir: Path,
    out_path: Path,
    columns: int = 2,
    tile_width: int = 640,
) -> Path:
    """Render a labeled PNG grid showing the top retrieved frame for each query."""
    if not answers:
        raise ValueError("Cannot build contact sheet with zero answers.")

    query_map = {q["id"]: q["text"] for q in queries}
    cols = max(1, min(columns, len(answers)))
    rows = math.ceil(len(answers) / cols)

    img_height = int(round(tile_width * 9 / 16))
    header_height = 78
    pad = 16
    tile_height = img_height + header_height

    canvas_w = cols * tile_width + (cols + 1) * pad
    canvas_h = rows * tile_height + (rows + 1) * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)

    title_font = _load_font(19)
    body_font = _load_font(15)

    for idx, ans in enumerate(answers):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (tile_width + pad)
        y0 = pad + r * (tile_height + pad)

        # Card background
        draw.rectangle(
            [x0, y0, x0 + tile_width, y0 + tile_height],
            fill=(36, 38, 46),
            outline=(72, 76, 88),
            width=1,
        )

        qid = ans["id"]
        status = ans.get("status", "UNKNOWN")
        if status == "FOUND" and ans.get("video_id") is not None:
            video_path = _find_video_file(videos_dir, str(ans["video_id"]))
            frame = extract_frame_at_time(video_path, float(ans["time_s"]))
            frame = frame.convert("RGB")
            frame.thumbnail((tile_width, img_height), Image.Resampling.LANCZOS)
            paste_x = x0 + (tile_width - frame.width) // 2
            paste_y = y0 + header_height + (img_height - frame.height) // 2
            canvas.paste(frame, (paste_x, paste_y))
            header = (
                f"{qid}  |  {ans['video_id']} @ {float(ans['time_s']):.2f}s"
                f"  |  score={float(ans['score']):.4f}"
            )
        else:
            header = f"{qid}  |  {status}"
            draw.rectangle(
                [x0 + 12, y0 + header_height + 12, x0 + tile_width - 12, y0 + tile_height - 12],
                fill=(48, 28, 32),
                outline=(170, 72, 82),
                width=2,
            )
            draw.text(
                (x0 + tile_width // 2 - 70, y0 + header_height + img_height // 2 - 12),
                "NOT FOUND",
                fill=(245, 130, 140),
                font=title_font,
            )

        draw.text((x0 + 12, y0 + 10), header, fill=(245, 245, 248), font=title_font)

        q_text = query_map.get(qid, "")
        wrapped = textwrap.wrap(q_text, width=74)[:2]
        for line_i, line in enumerate(wrapped):
            draw.text(
                (x0 + 12, y0 + 36 + line_i * 18),
                line,
                fill=(198, 204, 216),
                font=body_font,
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")
    return out_path
