# Engineering Agent Log

A concise log of key agent-assisted decisions and verification checks (private chat transcripts omitted).

## Stage 4 — Temporal Reasoning, Batched Verification & Final Benchmark

- **Instruction:** Support event-order queries across `V1–V4` and all 24 public queries (`all_public.json`), measure one optimization apples-to-apples (3 warm passes after 1 warm-up, GPU synchronized, caching disclosed), include two timestamped failure analyses, and produce a concise ≤2-page report with accepted/changed/rejected AI decisions.
- **Checks Run:**
  1. Visually checked `Q21–Q24` ground truth in `V2–V4` before coding and verified `14/14` unit tests (`python -m pytest -v`), including order-reversal and left/right-padded mask index checks.
  2. Ran baseline (`--no-batch-verify --disable-temporal`) and final (`--batch-verify`, temporal ON) back-to-back on the exact same Kaggle T4 GPU, shared 240-frame `SigLIP-SO400M-384` index (`67.14s`, `1.13 MB`), `all_public.json`, `max_image_width=1024`, and `torch.cuda.synchronize()` across 1 warm-up + 3 full warm passes (`72` timed queries each).
  3. Audited `stage4_temporal_debug.json` and `stage4_contact_sheet.png`: caught `Q23`'s wrong SigLIP anchor (`V4@17.0s → 19.0s` instead of bending at `V4@30–35s`) and disclosed the cold-HF-download vs warm-cache difference in `verifier_load_time_s` (`45.97s` vs `5.92s`).
- **Decision (Accepted / Changed / Rejected Summary):**
  - **Accepted:** `SigLIP-SO400M-384` + `Qwen2.5-VL-3B-Instruct` single-token `Yes/No` verifier (`4/4` hard negatives rejected, `Q11` recovered) and batched verification (`-9.4%` warm median, `-21.6%` cold start, score parity within `±0.008`).
  - **Changed:** Replaced global top-`K` with per-video top-1 selection, added SigLIP `padding="max_length"`, added `last_non_pad_indices()` for safe left-padded VLM batching, and added generic `before`/`after` two-pointer ordering (`Q22` fixed `NOT_FOUND → V2@20.0s`).
  - **Rejected:** Defaulting to `2×3` overlapping spatial tiling on top of `SigLIP-384` (`6.9×` encode time, `7.0×` index size, regressed `Q12`/`Q13` in Stage 2 ablation).

## Stage 3 — Negative Queries, Calibration & VLM Verification

- **Instruction:** Save the frozen Stage 2 baseline results on `V1–V4` and `Q01–Q20`, implement a principled `NOT_FOUND` rejection strategy, identify a calibration subset vs. held-out examples, and report false matches rejected vs. genuine matches lost.
- **Checks Run:**
  1. Audited `Q14–Q20` directly in `V1–V4` crops (`Q14, Q16, Q18, Q20` absent/attribute-mismatch hard negatives; `Q15, Q17, Q19` genuine subtle/small positives).
  2. Ran frozen Stage 2 (`SigLIP-SO400M-384`, `1×1`, `1.0 FPS`) plus native SigLIP `logit_scale`/`logit_bias` diagnostics and `Qwen/Qwen2.5-VL-3B-Instruct` single-token `Yes`/`No` probing on Kaggle T4×2. Confirmed pure SigLIP cosine (`>=0.12` tuned on calibration set) only rejected `1/4` negatives while losing `4/16` positives (`0/2` held-out negatives rejected!), and native SigLIP sigmoid (`>=0.50`) only rejected `2/4` negatives while losing `9/16` positives (`Q16=0.8539`, `Q18=0.7427` false accepts).
  3. Visually inspected `Q11` (`V4@33s`), `Q19` (`V4@18s`), and `Q16` (`V2@21s`) crops alongside VLM explanations, and verified `python -m pytest -v` (`11/11` passed including `test_stage3.py`).
- **Decision:** Adopt two-stage `SigLIP-SO400M-384` (per-video top-1, capped at `--max-candidates 8`) → `Qwen/Qwen2.5-VL-3B-Instruct` single-token `P(YES) >= 0.50` (un-tuned natural Bayes boundary). Achieved **`4/4` hard negatives rejected (2/2 calibration, 2/2 held-out)** and **`14/16` genuine positives kept (`Q07` tiny hydrant & `Q13` post-rise lost)** while fixing **`Q11`** (`V1@2s` → `V4@33s`). Kept `--verifier siglip` and `--verifier none` for CPU fallback and reproducibility, and documented borderline `Q12` and persistent `Q10` left/right confusion honestly.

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
