# Semantic Video Retrieval System

An iterative semantic video retrieval system built across four engineering checkpoints:

1. **Stage 1 — Semantic video retrieval:** searchable video index and baseline evaluation
2. **Stage 2 — Small objects and interactions:** error analysis and targeted improvements
3. **Stage 3 — Negative queries:** abstention / no-match rejection strategy and evaluation
4. **Stage 4 — Temporal reasoning and optimization:** ordered event queries and performance profiling

> Original assessment videos, local embeddings, model weights, and secrets are intentionally excluded from version control (see [`.gitignore`](.gitignore)).

## Repository Layout

```text
.
├── data/               # Local videos directory (contents gitignored)
├── src/                # Core indexing, retrieval, evaluation, and optimization modules
├── tests/              # Unit and sanity tests
├── pyproject.toml      # Tooling and pytest configuration
├── requirements.txt    # Python dependencies
└── README.md
```

## Setup

```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

## Data Placement

Place local videos under `data/videos/` (gitignored). See [`data/README.md`](data/README.md).

## Checkpoints & Results

| Stage | Summary | Key Metric(s) | Commit |
|---|---|---|---|
| Stage 1 | *Pending* | — | — |
| Stage 2 | *Pending* | — | — |
| Stage 3 | *Pending* | — | — |
| Stage 4 | *Pending* | — | — |

## Usage

*To be documented once Stage 1 CLI/pipeline is implemented.*
