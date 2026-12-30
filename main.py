"""CLI entrypoint for semantic video indexing and retrieval.

Required assessment interface:
    python main.py index --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import transformers

from src.contact_sheet import build_contact_sheet
from src.encoder import DEFAULT_MODEL_NAME, CLIPEncoder
from src.index_store import load_index, save_index
from src.retriever import search_queries
from src.sampler import discover_videos, extract_frame_at_time, get_video_info, iter_sampled_frames
from src.temporal import parse_temporal_query, select_ordered_per_video_candidates
from src.tiler import generate_views, parse_tile_grid
from src.verifier import (
    DEFAULT_REJECT_THRESHOLD,
    DEFAULT_VERIFIER_MODEL,
    VLMVerifier,
    apply_rejection,
    find_video_file,
    score_with_siglip_sigmoid,
    select_per_video_candidates,
)


def cmd_index(args: argparse.Namespace) -> int:
    videos_dir = Path(args.videos)
    out_dir = Path(args.out)
    tile_rows, tile_cols = parse_tile_grid(args.tiles)

    videos = discover_videos(videos_dir)
    print(f"Found {len(videos)} video(s) in {videos_dir}")

    t_start = time.perf_counter()
    encoder = CLIPEncoder(model_name=args.model, device=args.device)
    t_model_load = time.perf_counter() - t_start
    print(
        f"Loaded {encoder.model_name} on device={encoder.device} "
        f"(tiles={tile_rows}x{tile_cols}, overlap={args.tile_overlap}) in {t_model_load:.2f}s"
    )

    all_embeddings: list[np.ndarray] = []
    all_views: list[dict[str, Any]] = []
    video_summaries: list[dict[str, Any]] = []
    total_sampled_frames = 0
    decode_time_s = 0.0
    encode_time_s = 0.0

    for video_path in videos:
        info = get_video_info(video_path)
        video_id = video_path.stem

        t_dec0 = time.perf_counter()
        sampled = list(
            iter_sampled_frames(
                video_path,
                target_fps=args.fps,
                max_frames=args.max_frames_per_video,
            )
        )
        t_dec = time.perf_counter() - t_dec0
        decode_time_s += t_dec

        if not sampled:
            raise RuntimeError(f"Zero frames sampled from {video_path}")

        view_images = []
        view_meta = []
        for f in sampled:
            for view in generate_views(f.image, rows=tile_rows, cols=tile_cols, overlap=args.tile_overlap):
                view_images.append(view.image)
                view_meta.append(
                    {
                        "video_id": f.video_id,
                        "frame_idx": f.frame_idx,
                        "time_s": f.time_s,
                        "tile_id": view.tile_id,
                    }
                )

        t_enc0 = time.perf_counter()
        emb = encoder.encode_images(view_images, batch_size=args.batch_size)
        t_enc = time.perf_counter() - t_enc0
        encode_time_s += t_enc

        all_embeddings.append(emb)
        all_views.extend(view_meta)
        total_sampled_frames += len(sampled)
        video_summaries.append(
            {
                "video_id": video_id,
                "filename": video_path.name,
                "native_fps": round(float(info["fps"]), 3),
                "width": int(info["width"]),
                "height": int(info["height"]),
                "duration_s": float(info["duration_s"]),
                "sampled_frames": len(sampled),
                "views_indexed": len(view_meta),
            }
        )
        print(
            f"  {video_id}: {len(sampled)} frames -> {len(view_meta)} views "
            f"(decode={t_dec:.2f}s, encode={t_enc:.2f}s)"
        )

    embeddings = np.vstack(all_embeddings).astype(np.float32, copy=False)
    total_time_s = time.perf_counter() - t_start
    views_per_frame = 1 if (tile_rows == 1 and tile_cols == 1) else (1 + tile_rows * tile_cols)

    meta = {
        "model_name": encoder.model_name,
        "model_revision": encoder.model_revision,
        "device": encoder.device,
        "videos_dir": str(videos_dir.resolve()),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "sampling_strategy": "uniform_fps",
        "target_fps": args.fps,
        "tile_grid": f"{tile_rows}x{tile_cols}",
        "tile_overlap": args.tile_overlap,
        "views_per_frame": views_per_frame,
        "global_weight": args.global_weight,
        "unique_frames_processed": total_sampled_frames,
        "score_definition": (
            "cosine similarity between L2-normalized text and frame embeddings"
            if views_per_frame == 1
            else (
                "weighted sum global_weight * cosine(global) + "
                "(1 - global_weight) * max_tile(cosine(tile))"
            )
        ),
        "videos": video_summaries,
        "model_load_time_s": round(t_model_load, 3),
        "decode_time_s": round(decode_time_s, 3),
        "encode_time_s": round(encode_time_s, 3),
        "indexing_time_s": round(total_time_s, 3),
    }

    # Capture native SigLIP calibration parameters when available.
    if hasattr(encoder.model, "logit_scale") and hasattr(encoder.model, "logit_bias"):
        meta["logit_scale"] = round(float(encoder.model.logit_scale.detach().float().cpu().item()), 6)
        meta["logit_bias"] = round(float(encoder.model.logit_bias.detach().float().cpu().item()), 6)

    saved = save_index(out_dir=out_dir, embeddings=embeddings, frames=all_views, meta=meta)
    print(
        f"Saved index to {out_dir} | frames={total_sampled_frames} | views={saved['frames_processed']} "
        f"| dim={saved['embedding_dim']} | size={saved['index_size_bytes'] / 1024:.1f} KB "
        f"| total_time={saved['indexing_time_s']:.2f}s"
    )
    return 0


def _sync_cuda(device: str) -> None:
    if torch.cuda.is_available() and (device == "auto" or str(device).startswith("cuda")):
        torch.cuda.synchronize()


def _run_search_pass(
    queries: list[dict[str, str]],
    index: Any,
    encoder: CLIPEncoder,
    verifier_mode: str,
    vlm_verifier: VLMVerifier | None,
    videos_dir: Path | None,
    frame_cache: dict[tuple[str, float], Any],
    args: argparse.Namespace,
    sync_device: str,
) -> tuple[list[dict[str, Any]], list[float]]:
    answers: list[dict[str, Any]] = []
    latencies_ms: list[float] = []

    for q in queries:
        if "id" not in q or "text" not in q:
            raise ValueError(f"Each query must contain 'id' and 'text', got: {q!r}")

        _sync_cuda(sync_device)
        t0 = time.perf_counter()

        parsed = None if args.disable_temporal else parse_temporal_query(q["text"])
        if parsed is not None:
            embs = encoder.encode_texts([parsed.target_text, parsed.anchor_text])
            cands = select_ordered_per_video_candidates(
                index=index,
                target_embedding=embs[0],
                anchor_embedding=embs[1],
                relation=parsed.relation,
                min_gap_s=args.min_temporal_gap,
                max_candidates=args.max_candidates,
                global_weight=args.global_weight,
            )
            verify_text = parsed.target_text
        else:
            q_emb = encoder.encode_texts([q["text"]])[0]
            cands = select_per_video_candidates(
                index=index,
                query_embedding=q_emb,
                top_per_video=args.top_per_video,
                max_candidates=args.max_candidates,
                global_weight=args.global_weight,
            )
            verify_text = q["text"]

        if verifier_mode == "vlm":
            assert vlm_verifier is not None and videos_dir is not None
            images = []
            for c in cands:
                vid = str(c["video_id"])
                t_s = float(c["time_s"])
                key = (vid, t_s)
                if key not in frame_cache:
                    frame_cache[key] = extract_frame_at_time(find_video_file(videos_dir, vid), t_s)
                images.append(frame_cache[key])

            if args.batch_verify:
                probs = vlm_verifier.score_frames_batch(images, [verify_text] * len(images))
            else:
                probs = [vlm_verifier.score_frame(im, verify_text) for im in images]
            scored = [{**c, "verify_score": p} for c, p in zip(cands, probs)]
        else:
            if "logit_scale" in index.meta and "logit_bias" in index.meta:
                logit_scale = float(index.meta["logit_scale"])
                logit_bias = float(index.meta["logit_bias"])
            elif hasattr(encoder.model, "logit_scale") and hasattr(encoder.model, "logit_bias"):
                logit_scale = float(encoder.model.logit_scale.detach().float().cpu().item())
                logit_bias = float(encoder.model.logit_bias.detach().float().cpu().item())
            else:
                raise RuntimeError("SigLIP logit_scale/logit_bias unavailable for --verifier siglip")
            scored = score_with_siglip_sigmoid(cands, logit_scale=logit_scale, logit_bias=logit_bias)

        ans = apply_rejection(
            query_id=q["id"],
            scored_candidates=scored,
            threshold=args.reject_threshold,
            score_key="verify_score",
        )
        _sync_cuda(sync_device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(round(elapsed_ms, 3))
        answers.append(ans)

    return answers, latencies_ms


def cmd_search(args: argparse.Namespace) -> int:
    index_dir = Path(args.index)
    queries_path = Path(args.queries)
    out_path = Path(args.out)

    index = load_index(index_dir)
    queries = json.loads(queries_path.read_text(encoding="utf-8-sig"))
    if not isinstance(queries, list):
        raise ValueError(f"Expected JSON array of queries in {queries_path}")

    model_name = args.model or index.meta["model_name"]
    t_load0 = time.perf_counter()
    encoder = CLIPEncoder(model_name=model_name, device=args.device)
    load_time_s = time.perf_counter() - t_load0

    verifier_mode = args.verifier
    videos_dir: Path | None = Path(args.videos) if args.videos else None
    if videos_dir is None and index.meta.get("videos_dir"):
        candidate_dir = Path(str(index.meta["videos_dir"]))
        if candidate_dir.exists():
            videos_dir = candidate_dir

    if verifier_mode == "vlm" and videos_dir is None:
        print(
            "WARNING: --videos not provided and recorded videos_dir is unavailable; "
            "falling back to --verifier siglip.",
            file=sys.stderr,
        )
        verifier_mode = "siglip"

    verifier_load_s = 0.0
    vlm_verifier: VLMVerifier | None = None
    if verifier_mode == "none":
        answers, latency_stats = search_queries(
            index=index,
            encoder=encoder,
            queries=queries,
            warmup=args.warmup,
            global_weight=args.global_weight,
        )
    else:
        import statistics

        if verifier_mode == "vlm":
            t_v0 = time.perf_counter()
            vlm_verifier = VLMVerifier(model_name=args.verifier_model, device=args.device)
            verifier_load_s = time.perf_counter() - t_v0
            print(
                f"Loaded VLM verifier {args.verifier_model} on {vlm_verifier.device} "
                f"in {verifier_load_s:.2f}s"
            )

        frame_cache: dict[tuple[str, float], Any] = {}
        sync_dev = vlm_verifier.device if vlm_verifier is not None else encoder.device

        # Cold first query (includes first decode + first model execution; no frame cache hit).
        cold_ms = 0.0
        if args.warmup > 0:
            _, cold_lats = _run_search_pass(
                queries[:1], index, encoder, verifier_mode, vlm_verifier, videos_dir, frame_cache, args, sync_dev
            )
            cold_ms = cold_lats[0]
            for _ in range(args.warmup - 1):
                _run_search_pass(
                    queries, index, encoder, verifier_mode, vlm_verifier, videos_dir, frame_cache, args, sync_dev
                )

        # Measure warm_passes full passes of the query list (individual query timings).
        answers = []
        latencies_ms: list[float] = []
        passes = max(1, int(args.warm_passes))
        for _ in range(passes):
            pass_answers, pass_lats = _run_search_pass(
                queries, index, encoder, verifier_mode, vlm_verifier, videos_dir, frame_cache, args, sync_dev
            )
            answers = pass_answers
            latencies_ms.extend(pass_lats)

        if args.warmup == 0 and latencies_ms:
            cold_ms = latencies_ms[0]

        sorted_lat = sorted(latencies_ms)
        p95_idx = min(len(sorted_lat) - 1, int(round(0.95 * (len(sorted_lat) - 1))))
        latency_stats = {
            "verifier": verifier_mode,
            "verifier_model": args.verifier_model if verifier_mode == "vlm" else model_name,
            "verifier_load_time_s": round(verifier_load_s, 3),
            "batch_verify": bool(args.batch_verify),
            "temporal_enabled": not bool(args.disable_temporal),
            "min_temporal_gap_s": args.min_temporal_gap,
            "reject_threshold": args.reject_threshold,
            "top_per_video": args.top_per_video,
            "max_candidates": args.max_candidates,
            "caching_policy": (
                "in-memory decoded frame cache keyed by (video_id, time_s); "
                "query embeddings and VLM verification are recomputed on every query (no query-answer cache)"
            ),
            "warmup_passes": args.warmup,
            "warm_passes": passes,
            "num_queries": len(queries),
            "num_timed_warm_queries": len(latencies_ms),
            "cold_query_ms": round(cold_ms, 3),
            "warm_latencies_ms": latencies_ms,
            "warm_mean_ms": round(statistics.mean(latencies_ms), 3) if latencies_ms else 0.0,
            "warm_median_ms": round(statistics.median(latencies_ms), 3) if latencies_ms else 0.0,
            "warm_p95_ms": round(sorted_lat[p95_idx], 3) if sorted_lat else 0.0,
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(answers, indent=2) + "\n", encoding="utf-8")

    found_count = sum(1 for a in answers if a["status"] == "FOUND")
    print(
        f"Searched {len(queries)} queries against {len(index.frames)} indexed views "
        f"(model={model_name}, verifier={verifier_mode}, device={encoder.device}, "
        f"found={found_count}/{len(answers)}, load={load_time_s:.2f}s, "
        f"warm_mean={latency_stats['warm_mean_ms']:.1f}ms, "
        f"warm_p95={latency_stats['warm_p95_ms']:.1f}ms)"
    )
    for ans in answers:
        if ans["status"] == "FOUND":
            print(
                f"  {ans['id']}: FOUND -> {ans['video_id']} @ "
                f"{ans['time_s']:.2f}s (score={ans['score']:.4f})"
            )
        else:
            print(f"  {ans['id']}: NOT_FOUND")

    if args.contact_sheet:
        if videos_dir is None:
            raise ValueError("--videos is required when generating --contact-sheet")
        cs_path = build_contact_sheet(
            answers=answers,
            queries=queries,
            videos_dir=videos_dir,
            out_path=Path(args.contact_sheet),
        )
        print(f"Saved contact sheet to {cs_path}")

    if args.metrics_out:
        metrics_payload = {
            "index": index.meta,
            "search": {
                "model_name": model_name,
                "device": encoder.device,
                "model_load_time_s": round(load_time_s, 3),
                **latency_stats,
            },
        }
        metrics_path = Path(args.metrics_out)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved metrics to {metrics_path}")

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Semantic video retrieval CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_index = subparsers.add_parser("index", help="Index video files to disk")
    p_index.add_argument("--videos", required=True, help="Directory containing video files")
    p_index.add_argument("--out", required=True, help="Output directory for the saved index")
    p_index.add_argument("--fps", type=float, default=1.0, help="Target sampling FPS (default: 1.0)")
    p_index.add_argument("--model", default=DEFAULT_MODEL_NAME, help="Hugging Face model ID")
    p_index.add_argument(
        "--tiles",
        default="1x1",
        help="Spatial tile grid '<rows>x<cols>' in addition to global view (e.g. 1x1, 2x2, 2x3)",
    )
    p_index.add_argument(
        "--tile-overlap",
        type=float,
        default=0.15,
        help="Fractional overlap between adjacent tiles (default: 0.15)",
    )
    p_index.add_argument(
        "--global-weight",
        type=float,
        default=0.5,
        help="Default blend weight for global vs max-tile score (default: 0.5)",
    )
    p_index.add_argument("--batch-size", type=int, default=16, help="Image encoding batch size")
    p_index.add_argument("--device", default="auto", help="Torch device: auto, cpu, or cuda")
    p_index.add_argument(
        "--max-frames-per-video",
        type=int,
        default=None,
        help="Optional cap on sampled frames per video",
    )
    p_index.set_defaults(func=cmd_index)

    p_search = subparsers.add_parser("search", help="Search a saved index using text queries")
    p_search.add_argument("--index", required=True, help="Path to saved index directory")
    p_search.add_argument("--queries", required=True, help="Path to input queries JSON")
    p_search.add_argument("--out", required=True, help="Path to output answers JSON")
    p_search.add_argument("--model", default=None, help="Override model ID (defaults to index metadata)")
    p_search.add_argument(
        "--global-weight",
        type=float,
        default=None,
        help="Override global vs max-tile score weight (defaults to index metadata)",
    )
    p_search.add_argument(
        "--verifier",
        choices=("vlm", "siglip", "none"),
        default="vlm",
        help="Negative-query rejection verifier: vlm (default), siglip, or none",
    )
    p_search.add_argument(
        "--verifier-model",
        default=DEFAULT_VERIFIER_MODEL,
        help="Open-weights VLM verifier model ID (for --verifier vlm)",
    )
    p_search.add_argument(
        "--reject-threshold",
        type=float,
        default=DEFAULT_REJECT_THRESHOLD,
        help="Minimum verification probability to return FOUND (default: 0.5)",
    )
    p_search.add_argument(
        "--top-per-video",
        type=int,
        default=1,
        help="Top candidates per video passed to verifier (default: 1)",
    )
    p_search.add_argument(
        "--max-candidates",
        type=int,
        default=8,
        help="Maximum total candidates verified per query (default: 8)",
    )
    p_search.add_argument(
        "--batch-verify",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Verify all candidate frames for a query in one batched VLM forward pass (default: True)",
    )
    p_search.add_argument(
        "--disable-temporal",
        action="store_true",
        help="Disable generic before/after temporal decomposition (for baseline comparisons)",
    )
    p_search.add_argument(
        "--min-temporal-gap",
        type=float,
        default=0.5,
        help="Minimum separation in seconds between anchor and target frames (default: 0.5)",
    )
    p_search.add_argument(
        "--warm-passes",
        type=int,
        default=1,
        help="Number of full query passes measured after warm-up (default: 1)",
    )
    p_search.add_argument("--device", default="auto", help="Torch device: auto, cpu, or cuda")
    p_search.add_argument("--warmup", type=int, default=1, help="Number of warm-up queries before timing")
    p_search.add_argument("--videos", default=None, help="Videos directory (for --contact-sheet)")
    p_search.add_argument("--contact-sheet", default=None, help="Optional output PNG contact sheet path")
    p_search.add_argument("--metrics-out", default=None, help="Optional output JSON path for run metrics")
    p_search.set_defaults(func=cmd_search)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
