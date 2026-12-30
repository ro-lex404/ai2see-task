# Semantic Video Retrieval System

An iterative natural-language video retrieval system built across four engineering checkpoints:

1. **Stage 1 — Semantic video retrieval:** searchable disk-backed index and baseline evaluation
2. **Stage 2 — Small objects and interactions:** *pending*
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

Optional flags for `index`: `--fps` (default `1.0`), `--model` (default `openai/clip-vit-base-patch32`), `--batch-size` (default `16`), `--device` (`auto`/`cpu`/`cuda`).

Optional flags for `search`: `--videos <dir> --contact-sheet <path.png>` (render contact sheet), `--metrics-out <path.json>` (save latency/index metrics), `--warmup <n>` (default `1`).

`search` loads the saved `embeddings.npy` + `metadata.json` index from disk without re-indexing or requiring access to the original videos (videos are only read when `--contact-sheet` is requested).

## Score Meaning

Each answer's `score` is the **cosine similarity** between the L2-normalized CLIP text query embedding and the L2-normalized CLIP frame embedding (range `[-1.0, 1.0]`). Exact BLAS matrix-vector multiplication (`embeddings @ query_vec`) is used instead of an ANN index to avoid recall loss and overhead on small-to-medium frame collections.

## Stage 1 Design & Sampling Strategy

- **Strategy:** Uniform **1.0 FPS** sampling using sequential OpenCV `cap.grab()` / `cap.retrieve()` with explicit BGR-to-RGB conversion.
- **Timestamps:** Preserved deterministically relative to each supplied MP4 via `frame_idx / native_fps` (for 30 fps clips, stride = 30 frames → `0.0s, 1.0s, ..., 59.0s`).
- **Why 1.0 FPS:** Gives full 1-second temporal coverage across both 60-second clips (120 frames total) while keeping CPU indexing fast (~33s end-to-end) and the on-disk index tiny (~251 KB).
- **Known limitation:** Brief actions shorter than 1s or exact motion peaks between samples can be missed; single-frame CLIP scoring also ignores event order and negation (see Q05 analysis below).

## Stage 1 Benchmark & System Metrics

Recorded on Kaggle CPU (separate subprocesses for `index` and `search`; full raw record in [`results/metrics.json`](results/metrics.json)):

| Metric | Value |
|---|---|
| Model & weight ID | `openai/clip-vit-base-patch32` (`model_revision`: `null` via `config._commit_hash` on `transformers 5.20.2`) |
| Device | `cpu` (`torch 2.11.0+cpu`, `transformers 5.20.2`) |
| Videos indexed | 2 × 60.0s H.264 MP4 (`1920×1080`, `30.0 fps`) |
| Frames processed | 120 (`60` per video at `1.0 fps`) |
| Embedding dim / dtype | `512` / `float32` (L2-normalized) |
| Index size on disk | **256,723 bytes** (~250.7 KB: `245,888` B `embeddings.npy` + `10,835` B `metadata.json`) |
| Indexing time | **32.753s** total (`model_load=9.329s`, `decode=13.481s`, `encode=9.730s`) |
| Search model load (separate process) | `1.312s` |
| Cold first query latency | `75.586 ms` |
| Warm query latency (5 queries) | **mean `29.592 ms`**, median `29.230 ms`, p95 `30.897 ms` |

## Stage 1 Results

Outputs saved in [`results/answers.json`](results/answers.json) and visualized in [`results/contact_sheet.png`](results/contact_sheet.png):

| Query | Retrieved | Score | Visual Check |
|---|---|---|---|
| `Q01` — indoor waiting area with several rows of benches | `V1 @ 47.00s` | `0.2891` | Match — clear wide view of rows of benches |
| `Q02` — large white bus passing through foreground of parking lot | `V2 @ 20.00s` | `0.2943` | Match — white bus crossing foreground |
| `Q03` — someone riding a bicycle between parked cars | `V2 @ 34.00s` | `0.2862` | Match — cyclist clearly visible between parked cars |
| `Q04` — person seated on pink or red bench near a window | `V1 @ 22.00s` | `0.2610` | Match — person seated on pink/red bench near bright window (note: top-5 scores tightly clustered `0.2597–0.2610`) |
| `Q05` — pedestrian walking left across foreground *after the bus and bicycle are gone* | `V2 @ 19.00s` | `0.2218` | **Failure** — white bus dominates foreground; pedestrian actually appears later (`V2 ~40–58s`) |

![Stage 1 Contact Sheet](results/contact_sheet.png)

### Weak / Surprising Result Analysis: `Q05`

- **Observation:** `Q05` returned `V2 @ 19.00s` (`score=0.2218`), and all top-5 hits fell inside `V2 @ 17–21s` — **during** the white bus pass — with a noticeably lower cosine score (`0.2218`) than `Q01–Q04` (`0.2610–0.2943`). Visual inspection of `V2` shows a pedestrian actually walking left across the foreground *after* both the bus (~15–20s) and cyclist (~30–35s) exit (e.g., `V2 @ 40s, 50s, 55s`).
- **Explanation:** Single-vector CLIP behaves like a **bag of concepts** with poor negation/temporal-order understanding. The nouns `"bus"` and `"bicycle"` pull the query embedding toward frames with visually dominant bus/bicycle pixels: `Q05` scores `0.2218` at `V2 @ 19.0s` (bus) and `0.2100` at `V2 @ 34.0s` (bicycle), beating the actual pedestrian moment at `V2 @ 55.0s` (`0.2018`) by `+0.0200` (and `V2 @ 57.0s` at `0.2046`).
- **Testable Hypothesis:** Decomposing `Q05` into a positive target query (`"a pedestrian walking left across the foreground"`) and an explicit temporal/exclusion constraint (`t > max(t_bus, t_bicycle)`, or penalizing frames with high `"bus"`/`"bicycle"` similarity) should shift the top-1 prediction out of `17–21s` and into the `40–58s` window while raising similarity margins.

## Repository Layout

```text
.
├── main.py                  # CLI entrypoint (index / search)
├── src/
│   ├── sampler.py           # Sequential grab()/retrieve() uniform FPS sampler & frame extractor
│   ├── encoder.py           # CLIP dual-encoder wrapper with L2 normalization
│   ├── index_store.py       # NumPy + JSON disk index with validation checks
│   ├── retriever.py         # Exact cosine similarity search & warm latency profiling
│   └── contact_sheet.py     # Labeled PNG contact sheet renderer
├── tests/
│   └── test_baseline.py     # Unit tests (no weight downloads required)
├── results/
│   ├── answers.json         # Stage 1 retrieval outputs
│   ├── contact_sheet.png    # Visual verification grid
│   └── metrics.json         # Recorded index & latency metrics
├── AGENT_LOG.md             # Concise engineering decision log
├── CHANGELOG.md             # Checkpoint change history
├── pyproject.toml
└── requirements.txt
```

## Testing

```bash
python -m pytest -v
```

All 5 synthetic unit tests pass without downloading model weights (covering L2 normalization, index round-trip and validation, schema keys, dimension mismatch guards, BGR-to-RGB conversion, timestamps, and contact sheet generation).

## Checkpoints

| Stage | Summary | Result | Commit |
|---|---|---|---|
| Stage 1 | Uniform 1 FPS CLIP `ViT-B/32` baseline, disk index, contact sheet, `Q05` error analysis | 4/5 visual matches; `Q05` bag-of-words failure identified | `checkpoint-1` (current) |
| Stage 2 | *Pending* | — | — |
| Stage 3 | *Pending* | — | — |
| Stage 4 | *Pending* | — | — |

## Dataset Attribution

Test videos used locally during development are excerpts from **MEVA / Multiview Extended Video with Activities** (Kitware Inc. and IARPA, <https://mevadata.org/>), licensed under CC BY 4.0 (<https://creativecommons.org/licenses/by/4.0/>), trimmed/transcoded by AI2SEE. Videos are kept outside this public repository.
