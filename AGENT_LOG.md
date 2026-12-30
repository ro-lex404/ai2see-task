# Engineering Agent Log

A concise log of key agent-assisted decisions and verification checks (private chat transcripts omitted).

## Stage 2 — Error Analysis, 2×2 Ablation & Regression Audit

- **Instruction:** Run the frozen Stage 1 baseline on `V1–V4` and `Q01–Q13` before editing code, inspect misses in the original footage, predict an improvement, run a controlled evaluation comparing before/after frames, check regressions and compute cost, and add an automated test for an investigated failure.
- **Checks Run:**
  1. Ran the unmodified Stage 1 code (`c3357f1`) across `V1–V4` (`240` frames, `1.0 FPS`) on Kaggle CPU and extracted zoomed verification crops of `V1–V4`. This caught five clear baseline misses (`8/13`): `Q05` (wrong moment), `Q08` (wrong video: `V4@12s` vs `V3` drink table), `Q11` (wrong video: `V1@4s` vs `V4@30–35s` green shoes / high bun bending over bag), `Q12` (wrong moment: `V3@8s` empty table vs `V3@45–55s`), and **`Q13`** (wrong moment: `V4@58s`, after zooming into `V4@0–52s` revealed the person actually gets up at `7–12s`).
  2. Added SigLIP support (`padding="max_length"`, CUDA fp16 autocast, HF cache `model_revision` lookup) and opt-in `2×3` overlapping tiling, verified with `python -m pytest -v` (`8/8` passed, including `test_stage2.py` regression tests).
  3. Ran a controlled 2×2 ablation on Kaggle T4×2 (`A1: CLIP ViT-B/32 + 2×3`, `A2: SigLIP-SO400M-384 + 1×1`, `A3: SigLIP-SO400M-384 + 2×3` plus `global_weight` sweep `{0.0..1.0}`), visually inspecting zoomed crops for `Q06, Q07, Q10, Q11, Q12, Q13` across all configs.
- **Decision:** Promote **`A2` (`google/siglip-so400m-patch14-384`, `1×1` global)** as the new default (`8/13` → `11/13` with `Q05`, `Q08`, `Q12` fixed and `Q13` shifted `58s → 13s`), and **reject `2×3` tiling as the default** after ablation showed it cost `6.9×` encode time / `7.0×` index size while hurting `Q12`/`Q13` (and low `global_weight` lost scene context on `Q05`/`Q12`). Honestly documented the `Q10` left/right regression and persistent `Q11` miss for future VLM reranking / detector-crop work.

## Stage 1 — Baseline Build & Verification

- **Instruction:** Build a reproducible Stage 1 semantic video retrieval baseline implementing `main.py index` and `main.py search`, run it cleanly off the low-power local CPU, verify disk-index reuse in a second process, and diagnose weak retrievals.
- **Checks Run:**
  1. Verified synthetic unit tests (`python -m pytest -v`) — 5/5 passed covering L2 normalization, BGR-to-RGB channel ordering, deterministic `frame_idx / native_fps` timestamps, index round-trip/validation, output JSON schema, and contact sheet rendering.
  2. Verified `main.py index` and `main.py search` as **two separate subprocesses** on Kaggle CPU (`torch 2.11.0+cpu`, `transformers 5.20.2`), confirming `search` reads only `embeddings.npy` + `metadata.json` without re-indexing. Adding `_extract_feature_tensor()` in `src/encoder.py` prevented breakage across `transformers` 4.x vs 5.x return types.
  3. Visually inspected `results/contact_sheet.png` alongside 5-second overview strips of `V1` and `V2` and checked `V2` score curves for `Q05`.
- **Decision:** Keep the honest `ViT-B/32` 1 FPS baseline outputs for Stage 1 (4/5 visual matches: `Q01–Q04` correct, `Q05` wrong due to CLIP bag-of-words bias toward the dominant bus at `V2 @ 19.0s`, score `0.2218` vs `0.2018` at `V2 @ 55.0s`), rather than adding ad-hoc prompt hacks before Stage 2/4. Recorded `model_revision: null` transparently after noticing `config._commit_hash` was unset under `transformers 5.20.2`.
