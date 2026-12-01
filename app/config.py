"""Central configuration and portable environment bootstrap."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Optional

# Project root: .../Embedding gemma2 time line
PROJECT_ROOT = Path(__file__).resolve().parent.parent
BIN_DIR = PROJECT_ROOT / "bin"
MODELS_DIR = PROJECT_ROOT / "models"
HF_CACHE_DIR = MODELS_DIR / "hf_cache"
TORCH_CACHE_DIR = MODELS_DIR / "torch_cache"
NOTESOOP_DIR = MODELS_DIR / "Notesoop-STT-Ko-v2"
DOWNLOADS_DIR = PROJECT_ROOT / "downloads"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Hugging Face repositories
NOTESOOP_REPO_ID = "Phsoft-ai/Notesoop-STT-Ko-v2"
EMBEDDING_GEMMA_REPO_ID = "google/embeddinggemma-2"

# Pipeline constants
SAMPLE_RATE = 16000
BLOCK_DURATION_SEC = 3600.0  # 1-hour streaming block
MAX_VAD_CHUNK_SEC = 20.0     # Max speech segment length fed to GPU
MIN_VAD_CHUNK_SEC = 0.35     # Ignore ultra-short noise clicks
SAFETY_MARGIN_GB = 1.5       # VRAM safety margin after model load

SUPPORTED_MEDIA_EXTS = (
    ".mp4", ".mkv", ".ts", ".webm", ".mov", ".avi", ".flv", ".m4v",
    ".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma",
)


def setup_portable_env() -> None:
    """Pin Hugging Face / Torch caches inside the project folder for portability."""
    for d in (BIN_DIR, MODELS_DIR, HF_CACHE_DIR, TORCH_CACHE_DIR, DOWNLOADS_DIR, OUTPUTS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(HF_CACHE_DIR / "hub"))
    os.environ.setdefault("TORCH_HOME", str(TORCH_CACHE_DIR))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def get_ffmpeg_path() -> str:
    """Resolve ffmpeg.exe prioritizing the portable bin/ directory, then PATH, then imageio-ffmpeg."""
    candidates = [
        BIN_DIR / "ffmpeg.exe",
        PROJECT_ROOT / "ffmpeg.exe",
        PROJECT_ROOT.parent / "ffmpeg.exe",
    ]
    for p in candidates:
        if p.exists():
            return str(p)
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.exists(exe):
            return exe
    except Exception:
        pass
    raise FileNotFoundError(
        "ffmpeg.exe를 찾을 수 없습니다. 'bin/ffmpeg.exe'에 배치하거나 imageio-ffmpeg를 설치해주세요."
    )


def get_subprocess_startupinfo():
    """Return hidden-window STARTUPINFO on Windows."""
    if os.name == "nt":
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        return si
    return None


def probe_media_duration(media_path: str, ffmpeg_path: Optional[str] = None) -> float:
    """Extract total media duration in seconds using ffmpeg (no ffprobe required)."""
    ffmpeg_bin = ffmpeg_path or get_ffmpeg_path()
    cmd = [ffmpeg_bin, "-hide_banner", "-i", str(media_path)]
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        startupinfo=get_subprocess_startupinfo(),
    )
    stderr_txt = proc.stderr.decode("utf-8", errors="replace")
    m = re.search(r"Duration:\s*(\d+):(\d{2}):(\d{2}(?:\.\d+)?)", stderr_txt)
    if m:
        h, mn, s = int(m.group(1)), int(m.group(2)), float(m.group(3))
        return h * 3600.0 + mn * 60.0 + s
    return 0.0


def format_timestamp(seconds: float, include_ms: bool = False) -> str:
    """Format seconds into HH:MM:SS or SRT HH:MM:SS,mmm."""
    seconds = max(0.0, float(seconds))
    total_ms = int(round(seconds * 1000))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    if include_ms:
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
    return f"{h:02d}:{m:02d}:{s:02d}"


def sanitize_name(name: str, max_len: int = 120) -> str:
    """Make a Windows-safe filename stem."""
    cleaned = re.sub(r'[\\/:*?"<>|\r\n\t]+', "_", name).strip(" .")
    if not cleaned:
        cleaned = "untitled_media"
    return cleaned[:max_len].strip(" .")
