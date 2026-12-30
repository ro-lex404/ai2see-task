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
from src.sampler import discover_videos, get_video_info, iter_sampled_frames


def cmd_index(args: argparse.Namespace) -> int:
    videos_dir = Path(args.videos)
    out_dir = Path(args.out)

    videos = discover_videos(videos_dir)
    print(f"Found {len(videos)} video(s) in {videos_dir}")

    t_start = time.perf_counter()
    encoder = CLIPEncoder(model_name=args.model, device=args.device)
    t_model_load = time.perf_counter() - t_start
    print(f"Loaded {encoder.model_name} on device={encoder.device} in {t_model_load:.2f}s")

    all_embeddings: list[np.ndarray] = []
    all_frames: list[dict[str, Any]] = []
    video_summaries: list[dict[str, Any]] = []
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

        t_enc0 = time.perf_counter()
        emb = encoder.encode_images([f.image for f in sampled], batch_size=args.batch_size)
        t_enc = time.perf_counter() - t_enc0
        encode_time_s += t_enc

        all_embeddings.append(emb)
        for f in sampled:
            all_frames.append(
                {
                    "video_id": f.video_id,
                    "frame_idx": f.frame_idx,
                    "time_s": f.time_s,
                }
            )
        video_summaries.append(
            {
                "video_id": video_id,
                "filename": video_path.name,
                "native_fps": round(float(info["fps"]), 3),
                "width": int(info["width"]),
                "height": int(info["height"]),
                "duration_s": float(info["duration_s"]),
                "sampled_frames": len(sampled),
            }
        )
        print(
            f"  {video_id}: {len(sampled)} frames sampled "
            f"(decode={t_dec:.2f}s, encode={t_enc:.2f}s)"
        )

    embeddings = np.vstack(all_embeddings).astype(np.float32, copy=False)
    total_time_s = time.perf_counter() - t_start

    meta = {
        "model_name": encoder.model_name,
        "model_revision": encoder.model_revision,
        "device": encoder.device,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "sampling_strategy": "uniform_fps",
        "target_fps": args.fps,
        "score_definition": "cosine similarity between L2-normalized CLIP image and text embeddings",
        "videos": video_summaries,
        "model_load_time_s": round(t_model_load, 3),
        "decode_time_s": round(decode_time_s, 3),
        "encode_time_s": round(encode_time_s, 3),
        "indexing_time_s": round(total_time_s, 3),
    }

    saved = save_index(out_dir=out_dir, embeddings=embeddings, frames=all_frames, meta=meta)
    print(
        f"Saved index to {out_dir} | frames={saved['frames_processed']} "
        f"| dim={saved['embedding_dim']} | size={saved['index_size_bytes'] / 1024:.1f} KB "
        f"| total_time={saved['indexing_time_s']:.2f}s"
    )
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    index_dir = Path(args.index)
    queries_path = Path(args.queries)
    out_path = Path(args.out)

    index = load_index(index_dir)
    queries = json.loads(queries_path.read_text(encoding="utf-8"))
    if not isinstance(queries, list):
        raise ValueError(f"Expected JSON array of queries in {queries_path}")

    model_name = args.model or index.meta["model_name"]
    t_load0 = time.perf_counter()
    encoder = CLIPEncoder(model_name=model_name, device=args.device)
    load_time_s = time.perf_counter() - t_load0

    answers, latency_stats = search_queries(
        index=index,
        encoder=encoder,
        queries=queries,
        warmup=args.warmup,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(answers, indent=2) + "\n", encoding="utf-8")

    print(
        f"Searched {len(queries)} queries against {len(index.frames)} indexed frames "
        f"(model={model_name}, device={encoder.device}, load={load_time_s:.2f}s, "
        f"cold={latency_stats['cold_query_ms']:.1f}ms, "
        f"warm_mean={latency_stats['warm_mean_ms']:.1f}ms, "
        f"warm_p95={latency_stats['warm_p95_ms']:.1f}ms)"
    )
    for ans in answers:
        print(
            f"  {ans['id']}: {ans['status']} -> {ans['video_id']} @ "
            f"{ans['time_s']:.2f}s (score={ans['score']:.4f})"
        )

    if args.contact_sheet:
        if not args.videos:
            raise ValueError("--videos is required when generating --contact-sheet")
        cs_path = build_contact_sheet(
            answers=answers,
            queries=queries,
            videos_dir=Path(args.videos),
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
