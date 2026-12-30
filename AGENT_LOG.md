# Engineering Agent Log

A concise log of key agent-assisted decisions and verification checks (private chat transcripts omitted).

## Stage 1 — Baseline Build & Verification

- **Instruction:** Build a reproducible Stage 1 semantic video retrieval baseline implementing `main.py index` and `main.py search`, run it cleanly off the low-power local CPU, verify disk-index reuse in a second process, and diagnose weak retrievals.
- **Checks Run:**
  1. Verified synthetic unit tests (`python -m pytest -v`) — 5/5 passed covering L2 normalization, BGR-to-RGB channel ordering, deterministic `frame_idx / native_fps` timestamps, index round-trip/validation, output JSON schema, and contact sheet rendering.
  2. Verified `main.py index` and `main.py search` as **two separate subprocesses** on Kaggle CPU (`torch 2.11.0+cpu`, `transformers 5.20.2`), confirming `search` reads only `embeddings.npy` + `metadata.json` without re-indexing. Adding a feature-extraction helper (`_extract_feature_tensor`) in `src/encoder.py` prevented breakage across `transformers` 4.x vs 5.x return types.
  3. Visually inspected `results/contact_sheet.png` alongside 5-second overview strips of `V1` and `V2` and checked `V2` score curves for `Q05`.
- **Decision:** Keep the honest `ViT-B/32` 1 FPS baseline outputs for Stage 1 (4/5 visual matches: `Q01–Q04` correct, `Q05` wrong due to CLIP bag-of-words bias toward the dominant bus at `V2 @ 19.0s`, score `0.2218` vs `0.2018` at `V2 @ 55.0s`), rather than adding ad-hoc prompt hacks before Stage 2/4. Recorded `model_revision: null` transparently after noticing `config._commit_hash` was unset under `transformers 5.20.2`.
