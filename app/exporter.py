"""Timeline exporter for .txt, .srt, and .json outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .config import format_timestamp


def render_timeline_txt(sentences: List[dict]) -> str:
    """Render clean copy-pasteable timeline lines: `[HH:MM:SS] Sentence`."""
    lines = []
    for item in sentences:
        text = (item.get("text") or "").strip()
        if not text:
            continue
        ts = format_timestamp(item.get("start", 0.0), include_ms=False)
        lines.append(f"[{ts}] {text}")
    return "\n".join(lines) + ("\n" if lines else "")


def render_timeline_srt(sentences: List[dict]) -> str:
    """Render standard SubRip (.srt) subtitle file."""
    blocks = []
    idx = 1
    for item in sentences:
        text = (item.get("text") or "").strip()
        if not text:
            continue
        start = float(item.get("start", 0.0))
        end = max(start + 0.1, float(item.get("end", start + 1.0)))
        s_str = format_timestamp(start, include_ms=True)
        e_str = format_timestamp(end, include_ms=True)
        blocks.append(f"{idx}\n{s_str} --> {e_str}\n{text}\n")
        idx += 1
    return "\n".join(blocks)


def render_timeline_json(sentences: List[dict], metadata: Optional[dict] = None) -> str:
    payload = {
        "metadata": metadata or {},
        "total_sentences": len(sentences),
        "timeline": sentences,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def save_block_checkpoint(
    checkpoint_dir: Path,
    block_idx: int,
    block_start_sec: float,
    block_end_sec: float,
    sentences: List[dict],
) -> Tuple[Path, Path]:
    """Save 1-hour block checkpoint as both .json and .srt."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    stem = f"block_{block_idx:03d}"
    json_path = checkpoint_dir / f"{stem}.json"
    srt_path = checkpoint_dir / f"{stem}.srt"

    payload = {
        "block_index": block_idx,
        "block_start_sec": round(block_start_sec, 3),
        "block_end_sec": round(block_end_sec, 3),
        "sentences": sentences,
    }
    tmp_json = checkpoint_dir / f"{stem}.json.tmp"
    tmp_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_json.replace(json_path)

    tmp_srt = checkpoint_dir / f"{stem}.srt.tmp"
    tmp_srt.write_text(render_timeline_srt(sentences), encoding="utf-8")
    tmp_srt.replace(srt_path)
    return json_path, srt_path


def load_block_checkpoint(checkpoint_dir: Path, block_idx: int) -> Optional[List[dict]]:
    json_path = checkpoint_dir / f"block_{block_idx:03d}.json"
    if not json_path.exists():
        return None
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        return data.get("sentences", [])
    except Exception:
        return None


def export_all_formats(
    out_dir: Path,
    base_name: str,
    sentences: List[dict],
    metadata: Optional[dict] = None,
) -> Dict[str, Path]:
    """Write timeline.txt, timeline.srt, and timeline.json into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    txt_path = out_dir / f"{base_name}_timeline.txt"
    srt_path = out_dir / f"{base_name}_timeline.srt"
    json_path = out_dir / f"{base_name}_timeline.json"

    txt_path.write_text(render_timeline_txt(sentences), encoding="utf-8")
    srt_path.write_text(render_timeline_srt(sentences), encoding="utf-8")
    json_path.write_text(render_timeline_json(sentences, metadata=metadata), encoding="utf-8")

    return {"txt": txt_path, "srt": srt_path, "json": json_path}
