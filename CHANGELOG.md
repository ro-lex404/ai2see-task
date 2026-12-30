# Changelog

All notable changes across assessment checkpoints are documented in this file.

## [Stage 1] - 2026-12-30
### Added
- Timestamp-preserving uniform FPS video frame sampler (`src/sampler.py`) using sequential OpenCV `grab()`/`retrieve()` with explicit BGR-to-RGB conversion.
- CLIP dual-encoder wrapper (`src/encoder.py`) defaulting to `openai/clip-vit-base-patch32` with explicit L2 normalization and automatic CUDA/CPU selection.
- Disk-backed index storage (`src/index_store.py`) using NumPy (`embeddings.npy`) and JSON (`metadata.json`) with integrity validation (shape, finiteness, unit-norm check).
- Exact cosine-similarity retriever (`src/retriever.py`) with warm-up query timing (cold vs. warm mean/median/p95 latency).
- Contact sheet renderer (`src/contact_sheet.py`) labeling each top-1 frame with query ID, video ID, timestamp, similarity score, and wrapped query text.
- CLI entrypoint (`main.py`) implementing `index` and `search`.
- Unit test suite (`tests/test_baseline.py`) covering normalization, schema, disk round-trip, dimension checks, BGR-to-RGB conversion, and contact sheet generation.
