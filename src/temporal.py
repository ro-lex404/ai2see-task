"""Domain-agnostic temporal query parsing and ordered multi-event candidate selection."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.index_store import VideoIndex
from src.retriever import aggregate_frame_scores, score_frames

_LEAD_VERB_RE = re.compile(
    r"^(?:show(?:\s+me)?|find|locate|get|display|return)\s+",
    flags=re.IGNORECASE,
)
_LEADING_TEMP_RE = re.compile(
    r"^(after|before)\s+(.+?)\s*,\s*(?:show(?:\s+me)?|find|locate|get|display|return)?\s*(.+)$",
    flags=re.IGNORECASE,
)
_TRAILING_TEMP_RE = re.compile(
    r"^(.+?)\s*,?\s+\b(after|before)\b\s+(.+)$",
    flags=re.IGNORECASE,
)
_TRAILING_COMPLETION_RE = re.compile(
    r"\s+\b(?:are\s+gone|is\s+gone|have\s+gone|has\s+gone|have\s+left|has\s+left|"
    r"have\s+passed|has\s+passed|leaves?|exits?|appears?|arrives?|has\s+arrived|"
    r"have\s+arrived)(?:\s+there)?$",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class TemporalQuery:
    """Parsed two-event temporal query."""

    relation: str  # "after" or "before"
    target_text: str
    anchor_text: str
    raw_text: str


def _clean_clause(text: str, strip_completion: bool = False) -> str:
    cleaned = text.strip().strip(".,;:")
    cleaned = _LEAD_VERB_RE.sub("", cleaned).strip()
    if strip_completion:
        stripped = _TRAILING_COMPLETION_RE.sub("", cleaned).strip().strip(".,;:")
        if stripped:
            cleaned = stripped
    return cleaned


def parse_temporal_query(query_text: str) -> TemporalQuery | None:
    """Parse ``before`` / ``after`` two-event queries generically (zero query hardcoding).

    Supports:
      - Leading:  ``"After <anchor>, show <target>."``
      - Trailing: ``"Show <target>, before/after <anchor>."``
    Returns ``None`` for non-temporal queries.
    """
    raw = query_text.strip()
    if not raw:
        return None
    body = raw.rstrip(".!? ")

    m_lead = _LEADING_TEMP_RE.match(body)
    if m_lead:
        rel = m_lead.group(1).lower()
        anchor = _clean_clause(m_lead.group(2), strip_completion=True)
        target = _clean_clause(m_lead.group(3), strip_completion=False)
        if anchor and target:
            return TemporalQuery(relation=rel, target_text=target, anchor_text=anchor, raw_text=raw)

    m_trail = _TRAILING_TEMP_RE.match(body)
    if m_trail:
        target = _clean_clause(m_trail.group(1), strip_completion=False)
        rel = m_trail.group(2).lower()
        anchor = _clean_clause(m_trail.group(3), strip_completion=True)
        if anchor and target:
            return TemporalQuery(relation=rel, target_text=target, anchor_text=anchor, raw_text=raw)

    return None


def _group_scores_by_video(
    index: VideoIndex,
    query_embedding: np.ndarray,
    global_weight: float,
) -> dict[str, list[dict[str, Any]]]:
    view_scores = score_frames(index.embeddings, query_embedding)
    ranked = aggregate_frame_scores(view_scores, index.frames, global_weight=global_weight)
    by_video: dict[str, list[dict[str, Any]]] = {}
    for entry in ranked:
        by_video.setdefault(str(entry["video_id"]), []).append(entry)
    for rows in by_video.values():
        rows.sort(key=lambda r: float(r["time_s"]))
    return by_video


def select_ordered_per_video_candidates(
    index: VideoIndex,
    target_embedding: np.ndarray,
    anchor_embedding: np.ndarray,
    relation: str,
    min_gap_s: float = 0.5,
    max_candidates: int = 8,
    global_weight: float | None = None,
) -> list[dict[str, Any]]:
    """Select one temporally valid ``(anchor, target)`` pair per video.

    - For ``relation == "after"``:  selects ``t_target >= t_anchor + min_gap_s``.
    - For ``relation == "before"``: selects ``t_target <= t_anchor - min_gap_s``.

    The anchor timestamp is selected per video using ``anchor_embedding`` inside the
    prefix/suffix feasible window that maximizes ``target_score + anchor_score`` —
    preventing a brief noisy anchor spike from cutting off a valid target event.
    """
    if relation not in ("after", "before"):
        raise ValueError(f"relation must be 'after' or 'before', got {relation!r}")

    gw = float(index.meta.get("global_weight", 0.5)) if global_weight is None else global_weight
    target_by_vid = _group_scores_by_video(index, target_embedding, gw)
    anchor_by_vid = _group_scores_by_video(index, anchor_embedding, gw)

    candidates: list[dict[str, Any]] = []
    for vid, t_rows in target_by_vid.items():
        a_rows = anchor_by_vid.get(vid, [])
        if len(t_rows) < 2 or len(a_rows) < 2:
            continue

        times = np.array([float(r["time_s"]) for r in t_rows], dtype=np.float32)
        t_scores = np.array([float(r["score"]) for r in t_rows], dtype=np.float32)
        a_scores = np.array([float(r["score"]) for r in a_rows], dtype=np.float32)

        best_pair: tuple[float, int, int] | None = None
        if relation == "after":
            # Best anchor with t_anchor <= t_target - min_gap_s (two-pointer scan, O(T)).
            a_ptr = 0
            best_a_idx = -1
            for t_idx in range(len(times)):
                cutoff = times[t_idx] - min_gap_s
                while a_ptr < len(times) and times[a_ptr] <= cutoff:
                    if best_a_idx == -1 or a_scores[a_ptr] > a_scores[best_a_idx]:
                        best_a_idx = a_ptr
                    a_ptr += 1
                if best_a_idx != -1:
                    joint = float(t_scores[t_idx] + a_scores[best_a_idx])
                    if best_pair is None or joint > best_pair[0]:
                        best_pair = (joint, best_a_idx, t_idx)
        else:
            # relation == "before": best anchor with t_anchor >= t_target + min_gap_s.
            a_ptr = len(times) - 1
            best_a_idx = -1
            for t_idx in range(len(times) - 1, -1, -1):
                cutoff = times[t_idx] + min_gap_s
                while a_ptr >= 0 and times[a_ptr] >= cutoff:
                    if best_a_idx == -1 or a_scores[a_ptr] > a_scores[best_a_idx]:
                        best_a_idx = a_ptr
                    a_ptr -= 1
                if best_a_idx != -1:
                    joint = float(t_scores[t_idx] + a_scores[best_a_idx])
                    if best_pair is None or joint > best_pair[0]:
                        best_pair = (joint, best_a_idx, t_idx)

        if best_pair is None:
            continue

        joint_score, a_idx, t_idx = best_pair
        target_row = t_rows[t_idx]
        anchor_row = a_rows[a_idx]
        candidates.append(
            {
                **target_row,
                "score": float(target_row["score"]),
                "anchor_time_s": float(anchor_row["time_s"]),
                "anchor_score": float(anchor_row["score"]),
                "joint_score": joint_score,
                "relation": relation,
            }
        )

    candidates.sort(key=lambda c: float(c["joint_score"]), reverse=True)
    return candidates[:max_candidates]
