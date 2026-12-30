# Changelog

All notable changes across assessment checkpoints are documented in this file.

## [Stage 4] - 2026-12-30
### Added
- Generic `before`/`after` temporal query parser and `O(T)` two-pointer per-video ordered `(anchor, target)` selector (`src/temporal.py`).
- Batched multi-candidate VLM verification (`score_frames_batch`) with `attn_implementation="sdpa"`, left-padding, and `last_non_pad_indices()` safety helper in `src/verifier.py`.
- Synchronized GPU benchmarking flags (`--batch-verify` / `--no-batch-verify`, `--disable-temporal`, `--min-temporal-gap`, `--warm-passes`) and explicit caching-policy disclosure in `main.py`.
- Stage 4 unit tests (`tests/test_stage4.py`) covering temporal parsing, order-reversal rejection, and left/right-padded mask indexing (14/14 total passing).
- Final 24-query answers (`results/answers.json`, `results/stage4_answers.json`), contact sheets, synchronized baseline vs. final timing JSONs (3 warm passes × 24 = 72 queries), temporal debug JSON, and concise final report (`REPORT.md`).

### Changed
- `main.py search` now defaults to `--batch-verify` with generic temporal decomposition enabled (`Q22` fixed `NOT_FOUND → V2@20.0s`, warm median `-9.4%`: `3,795.0 ms → 3,439.0 ms`).

## [Stage 3] - 2026-12-30
### Added
- Candidate selection, binary visual-entailment verification, and abstention module (`src/verifier.py`) supporting:
  - Per-video top-1 candidate selection capped by `--max-candidates` (prevents distractor videos from crowding out true clips while bounding latency).
  - `Qwen/Qwen2.5-VL-3B-Instruct` single-token `Yes`/`No` `logsumexp` entailment scoring (`--verifier vlm`, default).
  - Native SigLIP calibrated sigmoid fallback (`--verifier siglip`) using `logit_scale` and `logit_bias` stored during indexing.
  - Exact `{"id", "status": "NOT_FOUND"}` output schema for rejected queries.
- `NOT_FOUND` card rendering in `src/contact_sheet.py`.
- Stage 3 unit tests (`tests/test_stage3.py`) covering exact `FOUND`/`NOT_FOUND` schemas, monotonic SigLIP sigmoid calibration, and per-video reranking recovery (`Q11`-style case).
- Stage 3 frozen baseline results, updated results, calibration vs. held-out evaluation JSON, contact sheet, and before/after visual comparison (`results/stage3_*`).

### Changed
- `main.py index` now records `videos_dir` and native SigLIP `logit_scale`/`logit_bias` in `index/metadata.json`.
- `main.py search` defaults to `--verifier vlm --reject-threshold 0.5 --top-per-video 1 --max-candidates 8` (with `--verifier siglip` and `--verifier none` retained for fast CPU fallback and Stage 2 reproduction).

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
