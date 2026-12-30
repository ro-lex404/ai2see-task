# Semantic Video Retrieval System

An iterative natural-language video retrieval system built across four engineering checkpoints:

1. **Stage 1 (`c3357f1`)** — uniform 1.0 FPS `CLIP ViT-B/32` baseline & disk-backed index (`4/5` on `V1–V2`)
2. **Stage 2 (`fb49cb7`)** — controlled 2×2 ablation → promoted `SigLIP-SO400M-384` `1×1`; rejected `2×3` tiling (`8/13 → 11/13` on `V1–V4`)
3. **Stage 3 (`4de65e0`)** — per-video top-1 → `Qwen/Qwen2.5-VL-3B-Instruct` single-token `Yes/No` entailment verifier (`4/4` hard negatives rejected, `14/16` positives kept, `Q11` fixed)
4. **Stage 4 (current)** — generic `before`/`after` temporal decomposition + batched VLM verification (`Q22` fixed, `Q05`/`Q24` boosted, `-9.4%` warm median latency across 72 synchronized GPU timings)

See [`REPORT.md`](REPORT.md) for the concise final engineering report, benchmark tables, failure analyses, and AI decision log.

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

## CLI Interface (Unchanged Across All Checkpoints)

Run from the repository root (works on any video directory, clip IDs, and query JSON without code edits):

```bash
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

Output format:
- Match: `{"id": "Q22", "status": "FOUND", "video_id": "V2", "time_s": 20.0, "score": 0.5273}`
- Rejected: `{"id": "Q16", "status": "NOT_FOUND"}`

Key flags for `index`: `--fps` (`1.0`), `--model` (`google/siglip-so400m-patch14-384`), `--tiles` (`1x1`, opt-in `2x3`), `--tile-overlap` (`0.15`), `--global-weight` (`0.5`), `--batch-size` (`16`), `--device` (`auto`/`cpu`/`cuda`).

Key flags for `search`: `--verifier` (`vlm` default | `siglip` fast CPU fallback | `none`), `--batch-verify` / `--no-batch-verify`, `--disable-temporal`, `--min-temporal-gap` (`0.5`), `--reject-threshold` (`0.5`), `--top-per-video` (`1`), `--max-candidates` (`8`), `--warmup` (`1`), `--warm-passes` (`1`), `--videos <dir>`, `--contact-sheet <path.png>`, `--metrics-out <path.json>`.

## Key Artifacts

- Final 24-query answers: [`results/answers.json`](results/answers.json) (copy: [`results/stage4_answers.json`](results/stage4_answers.json))
- Final contact sheet: [`results/stage4_contact_sheet.png`](results/stage4_contact_sheet.png)
- Stage 4 benchmark timings: [`results/stage4_baseline_metrics.json`](results/stage4_baseline_metrics.json) vs [`results/stage4_metrics.json`](results/stage4_metrics.json)
- Temporal decompositions: [`results/stage4_temporal_debug.json`](results/stage4_temporal_debug.json)
- Earlier checkpoints: `results/stage2_*`, `results/stage3_*`
- Concise report: [`REPORT.md`](REPORT.md) | Decision log: [`AGENT_LOG.md`](AGENT_LOG.md) | History: [`CHANGELOG.md`](CHANGELOG.md)

## Repository Layout

```text
.
├── main.py                  # CLI entrypoint (index / search)
├── src/
│   ├── sampler.py           # Sequential grab()/retrieve() uniform FPS sampler & frame extractor
│   ├── tiler.py             # Opt-in overlapping spatial grid generator (rows x cols + global)
│   ├── encoder.py           # CLIP & SigLIP dual-encoder wrapper (L2-norm, revision lookup, fp16 autocast)
│   ├── index_store.py       # NumPy + JSON disk index with integrity checks
│   ├── retriever.py         # Exact cosine similarity search & global/tile blending
│   ├── temporal.py          # Generic before/after parser & two-pointer ordered pair selector
│   ├── verifier.py          # Per-video candidate selection, SigLIP sigmoid, batched Qwen2.5-VL-3B verifier
│   └── contact_sheet.py     # Labeled PNG contact sheet renderer (FOUND & NOT_FOUND cards)
├── tests/                   # 14 unit & regression tests (no weight downloads required)
├── results/                 # Stage 1-4 answers, contact sheets, comparisons, metrics
├── REPORT.md                # <=2-page final engineering report
├── AGENT_LOG.md             # AI collaboration & verification log
├── CHANGELOG.md
├── pyproject.toml
└── requirements.txt
```

## Testing

```bash
python -m pytest -v
```

All **14** unit tests pass without downloading model weights (covering normalization, BGR→RGB, timestamps, index round-trip, small-edge-object tiling regression, `FOUND`/`NOT_FOUND` schemas, per-video rerank recovery, temporal clause parsing, order-reversal rejection, and left/right-padded token indexing).

## Dataset Attribution

Test videos used locally during development are excerpts from **MEVA / Multiview Extended Video with Activities** (Kitware Inc. and IARPA, <https://mevadata.org/>), licensed under CC BY 4.0 (<https://creativecommons.org/licenses/by/4.0/>), trimmed/transcoded by AI2SEE. Videos are kept outside this public repository.
