# Final Engineering Report — Semantic Video Retrieval (Stages 1–4)

## 1. System Architecture & Evolution

The pipeline uses two reproducible CLI commands (`main.py index` and `main.py search`) across four silent MEVA-derived 60s clips (`V1–V4`, 1920×1080; `V4` 1920×1072, 30 fps) and 24 public queries (`Q01–Q24`), with zero hardcoded answers or query keywords.

| Stage | Key Change | Outcome & Main Tradeoff |
|---|---|---|
| **Stage 1** (`c3357f1`) | Uniform `1.0 FPS` sequential sampling + `CLIP ViT-B/32` (`512-d`) + disk index | `4/5` on `V1–V2` (`Q05` failed: bus at `V2@19s`). Fast CPU baseline (`29.6 ms` warm). |
| **Stage 2** (`fb49cb7`) | 2×2 ablation → promoted **`SigLIP-SO400M-384`** (`1152-d`, `1×1`); rejected `2×3` tiling | `8/13 → 11/13` on `V1–V4` (`Q05, Q08, Q12` fixed; `Q13` `58s→13s`). Index grew `2.2×` (`1.13 MB`); `Q10` regressed (`left`→`behind`). |
| **Stage 3** (`4de65e0`) | Per-video top-1 → **`Qwen/Qwen2.5-VL-3B-Instruct`** single-token `P(YES) >= 0.50` verifier | **`4/4` hard negatives rejected**, `14/16` positives kept, **`Q11` fixed** (`V1@2s → V4@33s`). Cost: ~`4s/query` on T4; lost `Q07, Q13`. |
| **Stage 4** (final) | Generic `before`/`after` temporal decomposition (`src/temporal.py`) + **batched VLM verification** (`--batch-verify`) | **`Q22` fixed** (`NOT_FOUND → V2@20.0s`), `Q05` & `Q24` boosted, `4/4` negatives kept rejected; median warm latency reduced **`-9.4%` (`3.80s → 3.44s`)**. |

---

## 2. Temporal Reasoning (`src/temporal.py`)

`parse_temporal_query()` generically splits `before` / `after` clauses (both leading `"After <anchor>, show <target>"` and trailing `"Show <target>, before/after <anchor>"`), stripping completion verbs (`are gone`, `appears`, `has arrived there`) to form visual presence anchors. Inside each video independently, a two-pointer `O(T)` scan selects the ordered `(anchor, target)` pair maximizing `score(anchor) + score(target)` subject to strict separation (`t_target >= t_anchor + 0.5s` for `after`, `t_target <= t_anchor - 0.5s` for `before`), then returns the **target event timestamp**.

- **`Q22` (*bus before cyclist*):** **Fixed.** Baseline returned `NOT_FOUND`. Temporal decomposition found `anchor=V2@35.0s` (cyclist) and `target=V2@20.0s` (bus crossing orange lift), returning **`FOUND V2@20.0s (P=0.5273)`**.
- **`Q05` (*pedestrian after bus and bicycle are gone*):** Found `anchor=V2@34.0s` (cyclist) and `target=V2@51.0s`, raising VLM confidence **`0.6370 → 0.8597`**.
- **`Q24` (*dark-clothed person walking left after light-blue arrives*):** Found `anchor=V3@49.0s` and `target=V3@50.0s`, raising VLM confidence **`0.6549 → 0.7218`** (both figures clearly visible).
- **`Q21` (*dark-clothed pedestrian left of red SUV*):** **`FOUND V2@49.0s (P=0.7578)`** (visual match).
- **Stage 3 regression check:** All `4/4` hard negatives (`Q14, Q16, Q18, Q20`) stayed `NOT_FOUND`, and `Q11` stayed `FOUND V4@33.0s`.

---

## 3. Bottleneck Analysis & Measured Optimization

**Bottleneck:** In Stage 3, `Qwen2.5-VL-3B-Instruct` verification accounted for **>99%** of query latency because all 4 per-video candidate frames ran **sequentially** (batch size 1).

**Change tested (apples-to-apples):** Single **batched** left-padded forward pass across all `K=4` candidates per query (`score_frames_batch` + `last_non_pad_indices` safety helper + `attn_implementation="sdpa"`). Both runs shared the exact same Kaggle **T4** GPU (`torch 2.11.0+cu130`, `transformers 5.20.2`), same 240-frame index, same `all_public.json` (24 queries), same `max_image_width=1024` policy, `torch.cuda.synchronize()` before/after every query, **1 warm-up pass + 3 full warm passes (`72` individually timed queries)**, and identical in-memory decoded-frame caching *(keyed by `(video_id, time_s)`; query embeddings and VLM forward passes are recomputed on every query — no query-answer cache)*.

**Shared Index Metrics:** `240` frames (`1.0 FPS`, `1×1`), **`67.139s`** build time (`model_load=27.021s`, `decode=21.399s`, `encode=18.478s`), **`1,133,982` bytes (`1.13 MB`)** on disk (`1152-d float32`).

| Metric (`all_public.json`, 24 queries × 3 warm passes = 72) | Baseline (`--no-batch-verify --disable-temporal`) | Final (`--batch-verify` + temporal ON) | Delta |
|---|---|---|---|
| Verifier load *(HF disk cache note below)* | `45.971s` (cold download) | `5.918s` (warm cache) | *not from batching* |
| **Cold first query** (incl. MP4 decode) | `8,421.0 ms` | **`6,603.0 ms`** | **`-21.6%` (`1.28×`)** |
| **Warm median (all 72 queries)** | `3,795.0 ms` | **`3,439.0 ms`** | **`-9.4%` (`1.10×`)** |
| **Warm p95 (all 72 queries)** | `5,162.4 ms` | **`4,821.2 ms`** | **`-6.6%` (`1.07×`)** |
| Warm mean (all 72 queries) | `4,039.4 ms` | `3,696.8 ms` | `-8.5%` (`1.09×`) |
| Pass 1 median (cold frame decode) | `4,529.9 ms` | `4,265.3 ms` | `-5.8%` |
| Pass 2 / Pass 3 median (frame cache hit) | `3,781.1 / 3,784.5 ms` | **`3,420.5 / 3,425.6 ms`** | **`-9.5%` (`1.11×`)** |
| `FOUND` / `24` (negatives rejected) | `16 / 24` (`4/4` neg rej) | **`17 / 24` (`4/4` neg rej)** | `+Q22` fixed |

**Why `1.10×` instead of `4×`?** Four `1024×576` images already produce thousands of visual tokens that nearly saturate a single T4's FP16 compute; batching mainly eliminates 3 Python/kernel-launch cycles per query (~`360 ms`). Comparing Pass 1 vs Passes 2–3 also isolates cold MP4 frame-decode overhead at **`~750–840 ms/query`**. Batched probabilities matched sequential runs within `±0.008` on identical frames (e.g., `Q01: 0.9497`, `Q02: 0.9208`, `Q03: 0.8903 vs 0.8918`), confirming zero numerical regression.

---

## 4. Two Timestamped Failure Analyses

1. **`Q23` (`V4 @ 17.0s → 19.0s`, returned `NOT_FOUND`):**
   - *Query:* *"After bending down over a black bag, show the customer upright again with the bag on their shoulder at the snack table."*
   - *What happened:* The parser extracted the right clauses (`anchor="bending down over a black bag"`, `target="the customer upright again..."`), **but** SigLIP picked a weak wrong anchor at **`V4 @ 17.0s` (`anchor_score=0.0432`)** and paired it with **`V4 @ 19.0s` (`target_score=0.1206`)** — *before* the customer actually bends down at **`V4 @ 30–35s`**! The VLM correctly judged `V4@19.0s` as missing the shoulder bag and abstained (`NOT_FOUND`).
   - *Root cause & fix:* Additive `target + anchor` scoring let the flat corridor `target_score` overpower a noisy `0.0432` anchor peak. Verifying the **anchor frame** with the VLM (or using a person-pose keypoint drop / higher-weight anchor filter) would force the anchor into `V4@30–35s` and expose the true post-bending frames (`V4@38–58s`).

2. **`Q07` (`V2 @ 3.0s`, false abstention `NOT_FOUND`, `P=0.0927`):**
   - *Query:* *"Show a small red fire hydrant on grass at the edge of a parking lot."*
   - *What happened:* `SigLIP` retrieved the right video (`V2`, where the hydrant is statically visible on the far-left grass edge), **but** downscaling the `1920×1080` frame to `max_image_width=1024` shrank the hydrant to ~`15 px` wide, so `Qwen2.5-VL-3B` returned `P(YES)=0.0927` and rejected a genuine positive.
   - *Root cause & fix:* Uniform downscaling harms tiny edge objects during VLM verification. Running a selective high-resolution crop (e.g., open-vocabulary detector box or region zoom **only** on borderline/low-confidence VLM candidates) could rescue tiny objects like `Q07` without the `7×` indexing cost of dense `2×3` tiling. *(Additional known limit: on `Q10` at `V3@49.0s`, both `SigLIP` and `Qwen2.5-VL-3B` accepted the red-top person **behind** the chairs instead of left of them.)*

---

## 5. AI Collaboration Decision Log (Accepted / Changed / Rejected)

- **Accepted:** Upgrading to `google/siglip-so400m-patch14-384` (Stage 2) and adding two-stage `Qwen2.5-VL-3B-Instruct` single-token `Yes/No` entailment verification (Stage 3). *Evidence:* jumped `8/13 → 11/13` on Stage 2, achieved `4/4` hard-negative rejection (`14/16` pos kept) vs pure SigLIP sigmoid's `2/4` (`9` lost), and recovered `Q11`.
- **Changed:** Fixed two subtle AI-suggested bugs before trusting results — (1) added explicit `padding="max_length"` for SigLIP text encoding and `_extract_feature_tensor()` for `transformers` 4.x/5.x compatibility; (2) changed candidate selection from global top-`K` to **per-video top-1** (recovering `Q11` from `V1@2s → V4@33s`) and added `last_non_pad_indices()` for safe left-padded VLM batching.
- **Rejected:** Enabling dense **`2×3` overlapping spatial tiling** on top of `SigLIP-SO400M-384` by default. *Evidence:* in the controlled Stage 2 2×2 ablation, it increased encode time **`6.9×`** (`15.5s → 107.3s`) and index size **`7.0×`** (`1.13 MB → 7.92 MB`) while regressing `Q12` (`V3@52s → V3@39s`) and `Q13` (`V4@13s → V4@1s`), and pure max-tile (`gw=0`) lost scene context on `Q05`/`Q12`. Kept strictly opt-in (`--tiles 2x3`).
