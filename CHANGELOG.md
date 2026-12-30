# Changelog

All notable changes across assessment checkpoints are documented in this file.

## [Stage 2] - 2026-12-30
### Added
- Opt-in overlapping spatial tiling module (`src/tiler.py`) preserving all four frame edges alongside the full-frame `global` view.
- Multi-view score aggregation (`aggregate_frame_scores`, `rank_frames`) in `src/retriever.py` combining `global_weight * cosine(global) + (1 - global_weight) * max_tile(cosine(tile))`, backward-compatible with Stage 1 flat indexes.
- SigLIP support in `src/encoder.py` (fixed `padding="max_length"`, CUDA `float16` autocast, Hugging Face snapshot `model_revision` lookup).
- CLI flags `--tiles`, `--tile-overlap`, and `--global-weight` in `main.py` (UTF-8 BOM-safe query JSON loading with `utf-8-sig`).
- Stage 2 regression tests in `tests/test_stage2.py` (edge coverage, small-edge-object recovery vs. global-only failure, global context tie-breaking).
- Stage 2 baseline results, `A0–A3` 2×2 ablation summary, selected `A2` results, and before/after visual comparison (`results/stage2_*`).

### Changed
- Default encoder in `src/encoder.py` updated from `openai/clip-vit-base-patch32` to `google/siglip-so400m-patch14-384` (keeping `tiles="1x1"` default after ablation showed `2x3` tiling added ~7× index size/encode time while regressing `Q12`/`Q13`). Stage 1 remains reproducible via `--model openai/clip-vit-base-patch32 --tiles 1x1`.

## [Stage 1] - 2026-12-30
### Added
- Timestamp-preserving uniform FPS video frame sampler (`src/sampler.py`) using sequential OpenCV `grab()`/`retrieve()` with explicit BGR-to-RGB conversion.
- CLIP dual-encoder wrapper (`src/encoder.py`) defaulting to `openai/clip-vit-base-patch32` with explicit L2 normalization and automatic CUDA/CPU selection.
- Disk-backed index storage (`src/index_store.py`) using NumPy (`embeddings.npy`) and JSON (`metadata.json`) with integrity validation (shape, finiteness, unit-norm check).
- Exact cosine-similarity retriever (`src/retriever.py`) with warm-up query timing (cold vs. warm mean/median/p95 latency).
- Contact sheet renderer (`src/contact_sheet.py`) labeling each top-1 frame with query ID, video ID, timestamp, similarity score, and wrapped query text.
- CLI entrypoint (`main.py`) implementing `index` and `search`.
- Unit test suite (`tests/test_baseline.py`) covering normalization, schema, disk round-trip, dimension checks, BGR-to-RGB conversion, and contact sheet generation.
