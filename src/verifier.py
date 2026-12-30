"""Candidate selection, binary visual entailment verification, and abstention logic."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from src.index_store import VideoIndex
from src.retriever import aggregate_frame_scores, score_frames
from src.sampler import VIDEO_EXTENSIONS

DEFAULT_VERIFIER_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
DEFAULT_REJECT_THRESHOLD = 0.5


def sigmoid(x: float) -> float:
    """Numerically stable scalar sigmoid."""
    xc = max(-60.0, min(60.0, float(x)))
    return 1.0 / (1.0 + math.exp(-xc))


def format_found(
    query_id: str,
    video_id: str,
    time_s: float,
    score: float,
) -> dict[str, Any]:
    """Build exact assessment JSON record for a genuine match."""
    return {
        "id": query_id,
        "status": "FOUND",
        "video_id": str(video_id),
        "time_s": round(float(time_s), 3),
        "score": round(float(score), 4),
    }


def format_not_found(query_id: str) -> dict[str, str]:
    """Build exact assessment JSON record for a rejected (no-match) query."""
    return {"id": query_id, "status": "NOT_FOUND"}


def select_per_video_candidates(
    index: VideoIndex,
    query_embedding: np.ndarray,
    top_per_video: int = 1,
    max_candidates: int = 8,
    global_weight: float | None = None,
) -> list[dict[str, Any]]:
    """Select diverse high-scoring candidate frames (top-``top_per_video`` per clip).

    Selecting per video prevents one visually dominant distractor video from crowding
    out all candidates from the true clip before verification (e.g. Q11: V1 vs V4).
    Total candidates are capped at ``max_candidates`` to bound verification latency.
    """
    if top_per_video < 1:
        raise ValueError(f"top_per_video must be >= 1, got {top_per_video}")
    if max_candidates < 1:
        raise ValueError(f"max_candidates must be >= 1, got {max_candidates}")

    gw = float(index.meta.get("global_weight", 0.5)) if global_weight is None else global_weight
    view_scores = score_frames(index.embeddings, query_embedding)
    ranked = aggregate_frame_scores(view_scores, index.frames, global_weight=gw)

    counts: dict[str, int] = {}
    selected: list[dict[str, Any]] = []
    for entry in ranked:
        vid = str(entry["video_id"])
        if counts.get(vid, 0) >= top_per_video:
            continue
        counts[vid] = counts.get(vid, 0) + 1
        selected.append(entry)
        if len(selected) >= max_candidates:
            break
    return selected


def apply_rejection(
    query_id: str,
    scored_candidates: Sequence[dict[str, Any]],
    threshold: float = DEFAULT_REJECT_THRESHOLD,
    score_key: str = "verify_score",
) -> dict[str, Any]:
    """Pick the highest-scoring candidate and abstain if below ``threshold``."""
    if not scored_candidates:
        return format_not_found(query_id)

    best = max(scored_candidates, key=lambda c: float(c[score_key]))
    best_score = float(best[score_key])
    if best_score < threshold:
        return format_not_found(query_id)

    return format_found(
        query_id=query_id,
        video_id=str(best["video_id"]),
        time_s=float(best["time_s"]),
        score=best_score,
    )


def find_video_file(videos_dir: Path, video_id: str) -> Path:
    """Resolve ``video_id`` to a video file inside ``videos_dir``."""
    for ext in sorted(VIDEO_EXTENSIONS):
        candidate = videos_dir / f"{video_id}{ext}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not find video file for '{video_id}' in {videos_dir}")


def score_with_siglip_sigmoid(
    candidates: Sequence[dict[str, Any]],
    logit_scale: float,
    logit_bias: float,
) -> list[dict[str, Any]]:
    """Convert raw SigLIP cosine scores to native sigmoid match probabilities."""
    scale_exp = math.exp(logit_scale)
    out: list[dict[str, Any]] = []
    for c in candidates:
        prob = sigmoid(scale_exp * float(c["score"]) + logit_bias)
        out.append({**c, "verify_score": prob})
    return out


def last_non_pad_indices(attention_mask: np.ndarray) -> list[int]:
    """Return the index of the last non-pad token (``1``) for every row in a 2D mask.

    Works identically for both left-padded and right-padded causal LM batches.
    """
    if attention_mask.ndim != 2:
        raise ValueError(f"Expected 2D attention_mask, got shape {attention_mask.shape}")
    indices: list[int] = []
    for row in attention_mask:
        nz = np.flatnonzero(row)
        if nz.size == 0:
            raise ValueError("Encountered empty attention_mask row with no valid tokens.")
        indices.append(int(nz[-1]))
    return indices


class VLMVerifier:
    """Open-weights VLM visual entailment verifier using single-token Yes/No logits."""

    def __init__(
        self,
        model_name: str = DEFAULT_VERIFIER_MODEL,
        device: str = "auto",
        max_image_width: int = 1024,
    ) -> None:
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.model_name = model_name
        self.max_image_width = max_image_width
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.processor.tokenizer.padding_side = "left"

        use_cuda = (device == "auto" and torch.cuda.is_available()) or str(device).startswith("cuda")
        load_dtype = torch.float16 if use_cuda else torch.float32
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name,
            dtype=load_dtype,
            device_map="auto" if use_cuda else None,
            attn_implementation="sdpa",
        )
        if not use_cuda:
            self.model = self.model.to("cpu")
        self.model.eval()
        self.device = str(self.model.device)

        tok = self.processor.tokenizer
        self.yes_ids = sorted({tok.encode(s, add_special_tokens=False)[0] for s in ("Yes", "yes", "YES")})
        self.no_ids = sorted({tok.encode(s, add_special_tokens=False)[0] for s in ("No", "no", "NO")})

    def _resize(self, image: Image.Image) -> Image.Image:
        im = image.convert("RGB")
        if im.width > self.max_image_width:
            new_h = int(round(im.height * self.max_image_width / im.width))
            im = im.resize((self.max_image_width, new_h), Image.Resampling.LANCZOS)
        return im

    def _build_prompt(self, query_text: str) -> str:
        return (
            "Carefully inspect this image. Does it clearly show ALL details requested below, "
            "including exact object types, colors, clothing, location, and actions? "
            f'Request: "{query_text}"\n'
            "Answer with a single word: Yes or No."
        )

    def score_frame(self, image: Image.Image, query_text: str) -> float:
        """Return calibrated ``P(YES)`` entailment probability for a single frame."""
        return self.score_frames_batch([image], [query_text])[0]

    def score_frames_batch(
        self,
        images: Sequence[Image.Image],
        query_texts: Sequence[str],
    ) -> list[float]:
        """Compute calibrated ``P(YES)`` for multiple ``(image, query_text)`` pairs in one batch."""
        import torch

        if not images:
            return []
        if len(images) != len(query_texts):
            raise ValueError(f"Mismatched batch lengths: {len(images)} images vs {len(query_texts)} texts")

        resized = [self._resize(im) for im in images]
        texts: list[str] = []
        for im, qt in zip(resized, query_texts):
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": im},
                        {"type": "text", "text": self._build_prompt(qt)},
                    ],
                }
            ]
            texts.append(
                self.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            )

        inputs = self.processor(text=texts, images=resized, padding=True, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        mask_np = inputs["attention_mask"].detach().cpu().numpy()
        last_positions = last_non_pad_indices(mask_np)

        with torch.inference_mode():
            outputs = self.model(**inputs)
            probs: list[float] = []
            for row_i, pos in enumerate(last_positions):
                last_logits = outputs.logits[row_i, pos].float()
                yes_logit = float(torch.logsumexp(last_logits[self.yes_ids], dim=0).cpu().item())
                no_logit = float(torch.logsumexp(last_logits[self.no_ids], dim=0).cpu().item())
                probs.append(sigmoid(yes_logit - no_logit))
        return probs
