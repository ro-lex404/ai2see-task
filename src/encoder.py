"""Dual-encoder vision-language embedding wrapper (CLIP & SigLIP) with L2 normalization."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

DEFAULT_MODEL_NAME = "google/siglip-so400m-patch14-384"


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
    """Handle raw tensor outputs and BaseModelOutput-style objects across transformers 4.x/5.x."""
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state[:, 0]
    raise TypeError(f"Unsupported feature output type: {type(output)!r}")


def _resolve_model_revision(model_name: str, config: object) -> str | None:
    """Best-effort lookup of the exact Hugging Face commit SHA for reproducibility."""
    rev = getattr(config, "_commit_hash", None)
    if rev:
        return str(rev)
    try:
        from huggingface_hub import hf_hub_download

        cfg_path = Path(hf_hub_download(repo_id=model_name, filename="config.json", local_files_only=True))
        # Standard HF cache layout: .../snapshots/<40-char-sha>/config.json
        if cfg_path.parent.parent.name == "snapshots" and len(cfg_path.parent.name) >= 7:
            return cfg_path.parent.name
    except Exception:
        pass
    return None


class CLIPEncoder:
    """Thin wrapper supporting Hugging Face CLIP and SigLIP dual-encoder models."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME, device: str = "auto") -> None:
        self.model_name = model_name
        self.device = resolve_device(device)
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self.model_type = str(getattr(self.model.config, "model_type", "")).lower()
        self.is_siglip = "siglip" in self.model_type or "siglip" in model_name.lower()
        self.model_revision = _resolve_model_revision(model_name, self.model.config)

    def _autocast_ctx(self):
        if self.device.startswith("cuda"):
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        return nullcontext()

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
            with self._autocast_ctx():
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

        # SigLIP models are trained with fixed max-length padding (typically 64 tokens).
        padding_mode = "max_length" if self.is_siglip else True

        chunks: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            tok_kwargs: dict[str, object] = {
                "text": batch,
                "padding": padding_mode,
                "truncation": True,
                "return_tensors": "pt",
            }
            if self.is_siglip:
                max_len = getattr(self.model.config.text_config, "max_position_embeddings", 64)
                tok_kwargs["max_length"] = int(max_len)
            inputs = self.processor(**tok_kwargs)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with self._autocast_ctx():
                feats = _extract_feature_tensor(self.model.get_text_features(**inputs))
            feats = feats.float().cpu().numpy()
            chunks.append(l2_normalize(feats))

        return np.vstack(chunks).astype(np.float32, copy=False)
