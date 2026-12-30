# Semantic Video Retrieval System

An iterative natural-language video retrieval system built across four engineering checkpoints:

1. **Stage 1 — Semantic video retrieval:** uniform 1.0 FPS CLIP `ViT-B/32` baseline, disk-backed index, and `Q05` error analysis
2. **Stage 2 — Small objects and interactions:** controlled 2×2 ablation (`CLIP ViT-B/32` vs `SigLIP-SO400M-384` × `1×1` global vs `2×3` overlapping tiles), before/after comparison, regression & cost audit
3. **Stage 3 — Negative queries:** *pending*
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

Default Stage 2 configuration: `google/siglip-so400m-patch14-384`, `1.0 FPS`, `1×1` global view (with `--model`, `--tiles`, `--tile-overlap`, and `--global-weight` flags available to reproduce Stage 1 or any ablation).

Optional flags for `index`: `--fps` (default `1.0`), `--model`, `--tiles` (`<rows>x<cols>`, default `1x1`), `--tile-overlap` (default `0.15`), `--global-weight` (default `0.5`), `--batch-size` (default `16`), `--device` (`auto`/`cpu`/`cuda`).

Optional flags for `search`: `--videos <dir> --contact-sheet <path.png>`, `--metrics-out <path.json>`, `--global-weight <float>`, `--warmup <n>` (default `1`).

`search` loads the saved `embeddings.npy` + `metadata.json` index from disk without re-indexing or requiring access to the original videos (videos are only read when `--contact-sheet` is requested).

## Score Meaning

- For single-view (`1×1`) indexes: cosine similarity between L2-normalized text and frame embeddings (`[-1.0, 1.0]`). Note that **CLIP** and **SigLIP** live on different cosine scales (`SigLIP` scores are lower numerically, e.g., `0.07–0.20` vs CLIP's `0.22–0.31`) and are **not** probabilities — compare scores relative to candidates from the same model.
- For multi-view tiled indexes (`--tiles RxC`): `score = global_weight * cosine(global) + (1 - global_weight) * max_tile(cosine(tile))`.

---

## Stage 2 — Small Objects, Attributes, and Interactions (`V1–V4`, `Q01–Q13`)

### 1. Frozen Baseline Diagnosis (Before Any Code Changes)

Running the unmodified Stage 1 baseline (`openai/clip-vit-base-patch32`, `1.0 FPS`, `1×1` full-frame) across all four clips (`V1–V4`, 240 frames) and all 13 queries (`Q01–Q13`) yielded **`8 / 13` visual matches** (4/5 on `Q01–Q05`, 4/8 on `Q06–Q13`):

- **Baseline misses:**
  - `Q05` (`V2 @ 19.0s` — bus still present instead of pedestrian walking left at `V2 ~40–58s`)
  - `Q08` (**wrong video:** `V4 @ 12.0s` hallway snack table instead of `V3`'s left-edge silver drink dispensers near the gym bleachers)
  - `Q11` (**wrong video:** `V1 @ 4.0s` waiting room instead of `V4 @ 30–35s`, woman in black jacket, green shoes, and high bun bending over a bag on the floor)
  - `Q12` (**wrong moment:** `V3 @ 8.0s` empty drink table instead of `V3 @ 45–55s` where the person in light blue reaches toward the drinks)
  - `Q13` (**wrong moment:** `V4 @ 58.0s`, 48s too late — zoomed inspection showed the woman in blue is seated at `0–5s`, **rising around `7–12s`**, and standing from `15–58s`)
- **Hypothesis (recorded before ablation):** `CLIP ViT-B/32` downscales `1920×1080` (`V4`: `1920×1072`) frames to `224×224` with center-cropping, wiping out small/edge targets (`V3`'s left-edge drink table, `V4`'s narrow hallway corridor surrounded by ~45% blank wall/ceiling) and letting static backgrounds dominate global pooling. Upgrading to a higher-resolution stronger backbone (`google/siglip-so400m-patch14-384`) and/or overlapping `2×3` spatial tiling (preserving edges and blending `global_weight * global + (1 - global_weight) * max_tile`) should recover `Q08`, `Q11`, `Q12`, and `Q13`.

### 2. Controlled 2×2 Factorial Ablation

All runs indexed the exact same 4 clips at `1.0 FPS` (`240` unique frames). `index` and `search` ran in separate subprocesses.

| Config | Model (HF revision) | Views | Device | Index Size | Encode / Total Time | Warm Query (mean / p95) | Visual Match (`Q01–Q13`) |
|---|---|---|---|---|---|---|---|
| **`A0` (Baseline)** | `openai/clip-vit-base-patch32` (`null` on Stage 1 code) | `240` (`1×1`) | CPU | `512.7 KB` | `21.1s` / `57.6s` | `32.6` / `36.5 ms` | **`8 / 13`** |
| **`A1` (Tiling only)** | `openai/clip-vit-base-patch32` (`3d74acf9...`) | `1,680` (`2×3`, `gw=0.5`) | T4 CUDA | `3.62 MB` | `10.5s` / `43.3s` | `17.9` / `17.7 ms` | **`8 / 13`** (+`Q08`, −`Q01`) |
| **`A2` (Selected Winner)** | **`google/siglip-so400m-patch14-384`** (`9fdffc58...`) | `240` (`1×1`) | T4 CUDA | **`1.13 MB`** | `15.5s` / `62.6s` | **`24.1` / `25.4 ms`** | **`11 / 13`**\* |
| **`A3` (Backbone + Tiling)** | `google/siglip-so400m-patch14-384` (`9fdffc58...`) | `1,680` (`2×3`, `gw=0.5`) | T4 CUDA | `7.92 MB` | `107.3s` / `132.6s` | `28.1` / `29.0 ms` | **`10 / 13`**\* |

*\*`A2` gets 10 clear matches + `Q13` at `V4 @ 13.0s` (just finished standing up by the chair, ~2–3s after mid-rise at `10s`, vs baseline `58.0s`).*

**Key findings & negative result on `2×3` tiling:**
1. **`SigLIP-SO400M-384` (`1×1`, `A2`)** fixed **`Q05`** (`V2@19s` → `V2@57s`), **`Q08`** (`V4@12s` → `V3@46s`), and **`Q12`** (`V3@8s` → `V3@52s`), and shifted **`Q13`** from `V4@58s` → `V4@13s`.
2. **Naive uniform `2×3` tiling hurt when stacked on `SigLIP-384` (`A3`):** it cost **6.9× encode time** (`107.3s` vs `15.5s`) and **7.0× disk size** (`7.92 MB` vs `1.13 MB`), while regressing `Q12` (`V3@52s` → `V3@39s`, walking toward table instead of at it), `Q13` (`V4@13s` → `V4@1s`, still seated), and `Q06` (partially occluded frame).
3. **Pure `max_tile` (`gw=0.0`) lost scene context:** in the `global_weight` sweep inside [`results/stage2_ablation_summary.json`](results/stage2_ablation_summary.json), setting `gw ≤ 0.35` regressed `Q05` back to the white bus (`V2@18s`) and `Q12` back to the wrong video (`V4@9s` snack table, dropping `"gym bleachers"` context).
4. **Tiling kept as an opt-in flag (`--tiles 2x3`)** rather than enabled by default, because the measured ablation showed `SigLIP-384` global alone strictly dominates on accuracy, index size, and speed.

### 3. Before vs. After Comparison (`A0` vs. `A2`)

![Stage 2 Before vs After Comparison](results/stage2_comparison.png)

### 4. Regressions, Remaining Failures, and Cost

- **Regression on earlier query `Q10`:** *"red top standing on the wooden gym floor to the left of the entire block of chairs"* — `A0`/`A1` (`CLIP ViT-B/32`) returned `V3 @ 0.0s` (correctly **to the left** of the chairs). `A2`/`A3` (`SigLIP-384`) returned `V3 @ 49.0s` / `51.0s`, where the red-top person is **behind** the chairs. Left/right spatial-preposition binding remains weak even in SigLIP.
- **Persistent failure on `Q11`:** *"black jacket, green shoes and a high bun bending over a bag on the floor"* — **all four configs** returned `V1` (crowded waiting room with multiple black jackets and bags) instead of `V4 @ 30–35s`. Solving multi-attribute fine-grained queries inside a narrow dark corridor likely requires **person-detector-cropped embeddings** or **two-stage VLM reranking** rather than uniform grid crops.
- **Earlier queries `Q01–Q04`:** zero regressions in `A2` (`V1@41s`, `V2@18s`, `V2@34s`, `V1@27s`). `Q05` improved from `V2@19s` (bus) → `V2@57s` (pedestrian), though without explicit temporal ordering constraints yet (Stage 4).
- **Cost tradeoff (`A0` → `A2`):** embedding dim grows `512 → 1152` (`float32`), raising disk size **2.2×** (`512.7 KB → 1.13 MB`), warm CUDA query latency is **`24.1 ms`**, and `SigLIP-SO400M` model load is larger/slower on CPU than `ViT-B/32` — **worth it** for the +3 query jump and because SigLIP's sigmoid pretraining also helps Stage 3 calibration.

*(Baseline outputs: [`results/stage2_baseline_answers.json`](results/stage2_baseline_answers.json), [`results/stage2_baseline_contact_sheet.png`](results/stage2_baseline_contact_sheet.png), [`results/stage2_baseline_metrics.json`](results/stage2_baseline_metrics.json). Selected `A2` outputs: [`results/stage2_answers.json`](results/stage2_answers.json), [`results/stage2_contact_sheet.png`](results/stage2_contact_sheet.png), [`results/stage2_metrics.json`](results/stage2_metrics.json).)*

---

## Stage 1 — Initial Baseline Summary (`V1–V2`, `Q01–Q05`)

Recorded on Kaggle CPU (`openai/clip-vit-base-patch32`, `1.0 FPS`, `120` frames, `250.7 KB` index, `32.75s` index time, `29.6 ms` warm mean latency): 4/5 visual matches (`Q01–Q04`), with `Q05` failing (`V2 @ 19.0s`, score `0.2218` during bus pass vs `0.2018` at `V2 @ 55.0s` pedestrian). Preserved in [`results/answers.json`](results/answers.json), [`results/contact_sheet.png`](results/contact_sheet.png), and [`results/metrics.json`](results/metrics.json).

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
│   └── contact_sheet.py     # Labeled PNG contact sheet renderer
├── tests/
│   ├── test_baseline.py     # Stage 1 unit tests (no weight downloads)
│   └── test_stage2.py       # Stage 2 tiling & small-object regression tests
├── results/                 # Stage 1 & Stage 2 answers, contact sheets, comparison, metrics
├── AGENT_LOG.md             # Concise engineering decision & verification log
├── CHANGELOG.md             # Checkpoint change history
├── pyproject.toml
└── requirements.txt
```

## Testing

```bash
python -m pytest -v
```

All **8** unit tests pass without downloading model weights, including a regression test simulating the `Q08`/`Q11`/`Q12` small-edge-object failure mode (where global-only scoring picks a distractor while blended global + max-tile recovers the edge target, and global context breaks ties when local tiles match equally).

## Checkpoints

| Stage | Summary | Result | Commit |
|---|---|---|---|
| Stage 1 | Uniform 1 FPS CLIP `ViT-B/32` baseline, disk index, contact sheet, `Q05` analysis | `4 / 5` (`V1–V2`) | `c3357f1` |
| Stage 2 | Frozen baseline + 2×2 ablation (`CLIP/SigLIP` × `1×1/2×3`), switched default to `SigLIP-SO400M-384` `1×1` | `8 / 13` → `11 / 13` (`V1–V4`; `Q10` regressed, `Q11` still missed) | `checkpoint-2` (current) |
| Stage 3 | *Pending* | — | — |
| Stage 4 | *Pending* | — | — |

## Dataset Attribution

Test videos used locally during development are excerpts from **MEVA / Multiview Extended Video with Activities** (Kitware Inc. and IARPA, <https://mevadata.org/>), licensed under CC BY 4.0 (<https://creativecommons.org/licenses/by/4.0/>), trimmed/transcoded by AI2SEE. Videos are kept outside this public repository.
