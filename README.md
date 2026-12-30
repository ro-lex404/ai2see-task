# Semantic Video Retrieval System

An iterative natural-language video retrieval system built across four engineering checkpoints:

1. **Stage 1 — Semantic video retrieval:** uniform 1.0 FPS CLIP `ViT-B/32` baseline, disk-backed index, and `Q05` error analysis
2. **Stage 2 — Small objects and interactions:** controlled 2×2 ablation (`CLIP ViT-B/32` vs `SigLIP-SO400M-384` × `1×1` global vs `2×3` overlapping tiles), promoted `SigLIP-SO400M-384` `1×1`
3. **Stage 3 — Negative queries & abstention:** two-stage retrieve-then-verify (`SigLIP-SO400M-384` per-video top-1 → `Qwen/Qwen2.5-VL-3B-Instruct` single-token `Yes/No` entailment verifier), calibrated & held-out evaluation across `Q01–Q20`
4. **Stage 4 — Temporal reasoning and optimization:** *pending*

> Original assessment MP4s, local embeddings, model weights, and secrets are intentionally excluded from version control (see [`.gitignore`](.gitignore)).

## Setup

```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

## CLI Interface

Run from the repository root (works on any video directory, clip IDs, and query JSON):

```bash
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

Output format:
- Genuine match: `{"id": "Q15", "status": "FOUND", "video_id": "V1", "time_s": 4.0, "score": 0.9124}`
- Rejected query: `{"id": "Q16", "status": "NOT_FOUND"}`

Optional flags for `index`: `--fps` (default `1.0`), `--model` (`google/siglip-so400m-patch14-384`), `--tiles` (`<rows>x<cols>`, default `1x1`), `--tile-overlap` (default `0.15`), `--global-weight` (default `0.5`), `--batch-size` (default `16`), `--device` (`auto`/`cpu`/`cuda`).

Optional flags for `search`:
- `--verifier` (`vlm` default | `siglip` fast native sigmoid | `none` Stage 2 always-`FOUND`)
- `--verifier-model` (`Qwen/Qwen2.5-VL-3B-Instruct`), `--reject-threshold` (`0.5`), `--top-per-video` (`1`), `--max-candidates` (`8`)
- `--videos <dir>` (optional override; falls back to `videos_dir` stored in `index/metadata.json`, and gracefully falls back to `--verifier siglip` with a warning if video files are unavailable)
- `--contact-sheet <path.png>`, `--metrics-out <path.json>`, `--global-weight <float>`, `--warmup <n>`

## Score Meaning

- With `--verifier vlm` (Stage 3 default): `score` is the calibrated single-token **visual entailment probability** $P(\text{YES}) = \sigma(\text{logsumexp}(\text{logits}_{\text{Yes}}) - \text{logsumexp}(\text{logits}_{\text{No}}))$ from `Qwen/Qwen2.5-VL-3B-Instruct` on the selected candidate frame. Queries below `threshold` (default `0.50`) return `NOT_FOUND`.
- With `--verifier siglip`: native SigLIP sigmoid probability $\sigma(\exp(\text{logit\_scale}) \cdot \cos + \text{logit\_bias})$.
- With `--verifier none`: raw L2-normalized cosine similarity (or blended `global_weight * global + (1 - global_weight) * max_tile` for tiled indexes).

---

## Stage 3 — Negative Queries & Abstention (`V1–V4`, `Q01–Q20`)

### 1. Problem & Ground Truth Audit (`Q14–Q20`)

Visual inspection of `V1–V4` established 4 hard negatives and 3 genuine subtle positives among the new queries (16 positives and 4 negatives overall):

- **Hard negatives (`NOT_FOUND`):**
  - `Q14`: *"cyclist riding across the wooden floor of the gym"* (cross-video trap: cyclist in `V2`, gym in `V3`)
  - `Q16`: *"bright yellow school bus driving past parked cars"* (attribute swap: `V2` has a **white/blue coach bus**)
  - `Q18`: *"person in locker-lined hallway wearing bright yellow motorcycle helmet"* (missing object in `V4`)
  - `Q20`: *"red bicycle parked beside pink bench in waiting room"* (cross-video trap: pink bench in `V1`, bicycle in `V2`)
- **Genuine positives (`FOUND`):**
  - `Q15`: small freestanding sign on slim black pole beside pale wall (`V1`)
  - `Q17`: light-colored handbag on black bench beside seated person in light top (`V1`)
  - `Q19`: customer in dark sunglasses reaching toward seller across snack table (`V4`, visible around `18s` / `38s`)

### 2. Why Pure Dual-Encoder Thresholds Fail

Running the frozen Stage 2 baseline (`google/siglip-so400m-patch14-384`, `1×1`, `1.0 FPS`) on `Q01–Q20` showed severe overlap between hard negatives and genuine small-object positives (full per-query table in [`results/stage3_calibration_summary.json`](results/stage3_calibration_summary.json)):

- Hard negative **`Q16`** (*yellow school bus*) scored **`cos=0.1630` / native `sigP=0.8539` / `z=2.11`**, **higher than 9 of 16 real positives**.
- Hard negative **`Q18`** (*yellow motorcycle helmet*) scored **`cos=0.1567` / `sigP=0.7427`**.
- Genuine positives **`Q17`** (`cos=0.0592`, `sigP=0.0001`), **`Q06`** (`0.0677`, `0.0001`), **`Q15`** (`0.0866`, `0.0011`), and **`Q19`** (`0.0975`, `0.0037`) all scored far lower.
- `z-score` also failed (`Q14=2.06`, `Q16=2.11`, `Q20=2.00` exceeded `Q01=1.75`, `Q08=1.47`, `Q12=1.51`, `Q15=1.70`, `Q17=1.55`).

### 3. Rejection Rule & Calibration / Held-Out Split

- **Two-stage architecture (`src/verifier.py`):**
  1. `SigLIP-SO400M-384` retrieves **top-1 frame per video** (4 candidates for `V1–V4`, bounded by `--max-candidates 8`).
  2. `Qwen/Qwen2.5-VL-3B-Instruct` runs a **single forward pass** per candidate with a domain-agnostic prompt (*"Does it clearly show ALL details requested below, including exact object types, colors, clothing, location, and actions? Answer Yes or No."*), computing $P(\text{YES})$ from `logsumexp` of Yes vs. No token logits.
  3. Highest-$P(\text{YES})$ candidate is returned as `FOUND` if $P(\text{YES}) \ge 0.50$, otherwise `NOT_FOUND`.
- **Threshold selection (no overfitting):** **`τ = 0.50`** is the natural un-tuned Bayes boundary (`logit(YES) >= logit(NO)`). We still split the 20 queries into a disjoint **6-query calibration subset** (`Q02, Q04, Q06, Q07` pos + `Q14, Q16` neg) and **14-query held-out evaluation set** (`12` pos + `Q18, Q20` neg) to benchmark against tuned SigLIP cosine (`τ = 0.12`, best balanced accuracy on calibration) and native SigLIP sigmoid (`τ = 0.50`).

| Method | Calibration (6): Pos Kept / Neg Rej | Held-Out (14): Pos Kept / Neg Rej | **All 20: False Matches Rejected** | **All 20: Genuine Kept (Lost)** |
|---|---|---|---|---|
| **Stage 2 Baseline** (always `FOUND`) | `4/4` / `0/2` | `12/12` / `0/2` | `0 / 4` (0%) | `16 / 16` (`0` — no abstention) |
| **SigLIP raw cosine** (`>= 0.12`, calib-tuned) | `3/4` / `1/2` | `9/12` / `0/2` | `1 / 4` (25%) | `12 / 16` (`4` lost: `Q06, Q15, Q17, Q19`) |
| **SigLIP native sigmoid** (`>= 0.50`) | `1/4` / `1/2` | `6/12` / `1/2` | `2 / 4` (50%) | `7 / 16` (`9` lost) |
| **`SigLIP` → `Qwen2.5-VL-3B` `P(YES) >= 0.50`** | **`3/4` / `2/2`** | **`11/12` / `2/2`** | **`4 / 4` (100%)** | **`14 / 16` (`2` lost: `Q07, Q13`)** |

### 4. Visual Comparison & Honest Limitations

![Stage 3 Before vs After Comparison](results/stage3_comparison.png)

- **Hard-negative rejections (with VLM rationale):**
  - `Q14`: `P=0.0063` — *"does not show any cyclists or any activity related to cycling."*
  - `Q16`: `P=0.1097` — *"The bus in the image is white and blue, not yellow."*
  - `Q18`: `P=0.0233` — *"does not show any person wearing a bright yellow motorcycle helmet."*
  - `Q20`: `P=0.0070` — *"does not show any bicycles, let alone a red one, parked beside the pink bench."*
- **Bonus retrieval fix on `Q11`:** Per-video top-1 reranking **rejected** SigLIP's wrong #1 (`V1@2.0s`, `P=0.1259`) and **recovered `V4@33.0s` (`P=0.6077`)** — the actual woman in black jacket, green shoes, and high bun bending over the bag!
- **Two genuine matches lost (honest tradeoff):**
  - `Q07` (`V2@3.0s`, tiny distant fire hydrant, `P=0.0927`): resized to 1024px wide, the ~15px far-left hydrant is too small for confident verification.
  - `Q13` (`V4@13.0s`, getting up from chair, `P=0.4417`): rejected honestly because `V4@13s` is 2–3s *after* mid-rise (`V4@10s`).
- **Remaining subtle caveats:** On `Q12` (`V3@52s`), single-token `P(YES)=0.5195` is borderline (free-form explanation started with `"No."`), and on `Q10` (`V3@49s`), `Qwen2.5-VL-3B` still accepted the red-top person behind the chairs (`P=0.8333`), confirming left/right spatial confusion persists.
- **Compute cost (Kaggle T4×2):** `Qwen2.5-VL-3B-Instruct` load `44.67s`, single-token verification **`1,092 ms/frame`** (~`4.4s/query` across 4 per-video candidates, total `116.18s` across 80 candidates including explanation generations). Compared to Stage 2's `23.0 ms/query`, Stage 3 trades ~4.4s per query for eliminating 100% of hard-negative false accepts while recovering `Q11`. Fast zero-extra-model fallback remains available via `--verifier siglip`.

*(Artifacts: [`results/stage3_baseline_answers.json`](results/stage3_baseline_answers.json), [`results/stage3_baseline_contact_sheet.png`](results/stage3_baseline_contact_sheet.png), [`results/stage3_baseline_metrics.json`](results/stage3_baseline_metrics.json), [`results/stage3_answers.json`](results/stage3_answers.json), [`results/stage3_contact_sheet.png`](results/stage3_contact_sheet.png), [`results/stage3_calibration_summary.json`](results/stage3_calibration_summary.json).)*

---

## Stage 2 — Small Objects & Interactions Summary (`V1–V4`, `Q01–Q13`)

Controlled 2×2 ablation (`{CLIP ViT-B/32, SigLIP-SO400M-384} × {1×1 global, 2×3 overlapping tiles}`) promoted **`google/siglip-so400m-patch14-384` `1×1`** (`8/13 → 11/13`, `1.13 MB` index, `24.1 ms` warm CUDA latency). Rejected `2×3` tiling as default (negative result: `6.9×` encode time / `7.0×` index size, regressed `Q12`/`Q13`, low `global_weight` lost scene context on `Q05`/`Q12`). Full comparison in [`results/stage2_comparison.png`](results/stage2_comparison.png) and [`results/stage2_ablation_summary.json`](results/stage2_ablation_summary.json).

## Stage 1 — Initial Baseline Summary (`V1–V2`, `Q01–Q05`)

Uniform `1.0 FPS` `openai/clip-vit-base-patch32` on Kaggle CPU (`120` frames, `250.7 KB` index, `32.75s` index time, `29.6 ms` warm mean latency): `4/5` visual matches (`Q05` bag-of-words failure at `V2@19.0s`). Preserved in [`results/answers.json`](results/answers.json), [`results/contact_sheet.png`](results/contact_sheet.png), and [`results/metrics.json`](results/metrics.json).

---

## Repository Layout

```text
.
├── main.py                  # CLI entrypoint (index / search)
├── src/
│   ├── sampler.py           # Sequential grab()/retrieve() uniform FPS sampler & frame extractor
│   ├── tiler.py             # Opt-in overlapping spatial grid generator (rows x cols + global)
│   ├── encoder.py           # CLIP & SigLIP dual-encoder wrapper (L2-norm, revision lookup, fp16 autocast)
│   ├── index_store.py       # NumPy + JSON disk index with validation checks
│   ├── retriever.py         # Exact cosine similarity search, global/tile blending, latency profiling
│   ├── verifier.py          # Per-video candidate selection, SigLIP sigmoid, Qwen2.5-VL-3B Yes/No verifier
│   └── contact_sheet.py     # Labeled PNG contact sheet renderer (FOUND frames & NOT_FOUND cards)
├── tests/
│   ├── test_baseline.py     # Stage 1 unit tests (no weight downloads)
│   ├── test_stage2.py       # Stage 2 tiling & small-object regression tests
│   └── test_stage3.py       # Stage 3 schema, rejection, & per-video rerank tests
├── results/                 # Stage 1, 2, & 3 answers, contact sheets, comparisons, calibration & metrics
├── AGENT_LOG.md             # Concise engineering decision & verification log
├── CHANGELOG.md             # Checkpoint change history
├── pyproject.toml
└── requirements.txt
```

## Testing

```bash
python -m pytest -v
```

All **11** unit tests pass without downloading model weights.

## Checkpoints

| Stage | Summary | Result | Commit |
|---|---|---|---|
| Stage 1 | Uniform 1 FPS CLIP `ViT-B/32` baseline, disk index, `Q05` analysis | `4 / 5` (`V1–V2`) | `c3357f1` |
| Stage 2 | Frozen baseline + 2×2 ablation → `SigLIP-SO400M-384` `1×1` | `8 / 13` → `11 / 13` (`V1–V4`) | `fb49cb7` |
| Stage 3 | Per-video top-1 `SigLIP` → `Qwen2.5-VL-3B` `P(YES) >= 0.50` verifier | `4 / 4` neg rej, `14 / 16` pos kept (`Q11` fixed!) | `checkpoint-3` (current) |
| Stage 4 | *Pending* | — | — |

## Dataset Attribution

Test videos used locally during development are excerpts from **MEVA / Multiview Extended Video with Activities** (Kitware Inc. and IARPA, <https://mevadata.org/>), licensed under CC BY 4.0 (<https://creativecommons.org/licenses/by/4.0/>), trimmed/transcoded by AI2SEE. Videos are kept outside this public repository.
