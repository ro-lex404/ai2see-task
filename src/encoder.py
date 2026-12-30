"""CLIP image/text embedding wrapper with explicit L2 normalization."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

DEFAULT_MODEL_NAME = "openai/clip-vit-base-patch32"


def resolve_device(device: str = "auto") -> str:
    """Resolve ``'auto'`` to CUDA if available, otherwise CPU."""
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize rows of a 2D float32 numpy array."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D array, got shape {arr.shape}")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return (arr / norms).astype(np.float32, copy=False)


def _extract_feature_tensor(output: object) -> torch.Tensor:
    """Handle both raw tensor outputs and BaseModelOutput-style objects."""
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state[:, 0]
    raise TypeError(f"Unsupported feature output type: {type(output)!r}")


class CLIPEncoder:
    """Thin wrapper around Hugging Face dual-encoder CLIP models."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME, device: str = "auto") -> None:
        self.model_name = model_name
        self.device = resolve_device(device)
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self.model_revision = getattr(self.model.config, "_commit_hash", None)

    @torch.inference_mode()
    def encode_images(self, images: Sequence[Image.Image], batch_size: int = 16) -> np.ndarray:
        """Encode PIL RGB images into L2-normalized float32 embeddings ``[N, D]``."""
        if not images:
            return np.empty((0, 0), dtype=np.float32)
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")

        chunks: list[np.ndarray] = []
        for start in range(0, len(images), batch_size):
            batch = list(images[start : start + batch_size])
            inputs = self.processor(images=batch, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            feats = _extract_feature_tensor(self.model.get_image_features(**inputs))
            feats = feats.float().cpu().numpy()
            chunks.append(l2_normalize(feats))

        return np.vstack(chunks).astype(np.float32, copy=False)

    @torch.inference_mode()
    def encode_texts(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """Encode text queries into L2-normalized float32 embeddings ``[M, D]``."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")

        chunks: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            inputs = self.processor(
                text=batch,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            feats = _extract_feature_tensor(self.model.get_text_features(**inputs))
            feats = feats.float().cpu().numpy()
            chunks.append(l2_normalize(feats))

        return np.vstack(chunks).astype(np.float32, copy=False)
