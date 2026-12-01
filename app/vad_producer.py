"""
Stage 1: CPU Producer Thread.
- Streams media in 1-hour (3,600s) blocks via FFmpeg (16kHz Mono float32 PCM).
- Filters silence/BGM with Silero VAD (ONNX) and cuts speech segments up to 20 seconds.
- Performs CPU Mel-spectrogram extraction & Length Bucketing (`pin_memory=True`)
  before pushing to Queue 1.
"""

from __future__ import annotations

import queue
import subprocess
import threading
from dataclasses import dataclass
from typing import Callable, List, Optional, Set, Tuple

import numpy as np
import torch
from silero_vad import get_speech_timestamps, load_silero_vad

from .config import (
    BLOCK_DURATION_SEC,
    MAX_VAD_CHUNK_SEC,
    MIN_VAD_CHUNK_SEC,
    SAMPLE_RATE,
    get_ffmpeg_path,
    get_subprocess_startupinfo,
)

LogCB = Optional[Callable[[str], None]]


@dataclass
class PreparedSegment:
    block_idx: int
    block_start_sec: float
    seg_idx: int
    vad_start_sec: float
    vad_end_sec: float
    f_in: torch.Tensor
    fm_in: torch.Tensor
    n_audio: int
    n_audio_pad: int


@dataclass
class BlockEndMarker:
    block_idx: int
    block_start_sec: float
    block_end_sec: float
    total_segments: int


def _put_cancellable(q: queue.Queue, item: object, cancel_event: threading.Event) -> bool:
    while not cancel_event.is_set():
        try:
            q.put(item, timeout=0.2)
            return True
        except queue.Full:
            continue
    return False


def _extract_pcm_block(
    media_path: str,
    start_sec: float,
    duration_sec: float,
    ffmpeg_bin: str,
    cancel_event: threading.Event,
) -> np.ndarray:
    """Decode one time block directly to 16kHz mono float32 PCM via FFmpeg stdout."""
    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        "0",
    ]
    if start_sec > 0:
        cmd.extend(["-ss", f"{start_sec:.3f}"])
    if duration_sec > 0:
        cmd.extend(["-t", f"{duration_sec:.3f}"])
    cmd.extend([
        "-i", str(media_path),
        "-vn",
        "-f", "f32le",
        "-ac", "1",
        "-ar", str(SAMPLE_RATE),
        "pipe:1",
    ])

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        startupinfo=get_subprocess_startupinfo(),
    )
    chunks: List[bytes] = []
    assert proc.stdout is not None
    try:
        while True:
            if cancel_event.is_set():
                proc.kill()
                return np.empty(0, dtype=np.float32)
            buf = proc.stdout.read(1024 * 512)
            if not buf:
                break
            chunks.append(buf)
        proc.wait()
    finally:
        if proc.stdout:
            proc.stdout.close()
        if proc.stderr:
            proc.stderr.close()

    if cancel_event.is_set():
        return np.empty(0, dtype=np.float32)

    raw = b"".join(chunks)
    if not raw:
        return np.empty(0, dtype=np.float32)
    # Trim trailing incomplete float32 bytes if any
    valid_bytes = (len(raw) // 4) * 4
    return np.frombuffer(raw[:valid_bytes], dtype=np.float32).copy()


def _enforce_max_segment_len(
    wav_np: np.ndarray,
    spans: List[Tuple[int, int]],
    max_samples: int,
    min_samples: int,
) -> List[Tuple[int, int]]:
    """
    Guarantee every speech span is <= `max_samples` (20s).
    If a span exceeds max_samples, splits near the lowest-energy window.
    """
    refined: List[Tuple[int, int]] = []
    search_margin = int(1.5 * SAMPLE_RATE)  # search +/-1.5s around target cut

    for s, e in spans:
        cur = s
        while e - cur > max_samples:
            target = cur + max_samples
            lo = max(cur + min_samples, target - search_margin)
            hi = min(e - min_samples, target)
            if hi > lo + 1600:
                window = wav_np[lo:hi]
                # Compute 50ms RMS energy to cut at natural pause
                step = 800
                n_win = len(window) // step
                if n_win > 0:
                    rms = np.sqrt(np.mean(window[: n_win * step].reshape(n_win, step) ** 2, axis=1))
                    cut = lo + int(np.argmin(rms)) * step
                else:
                    cut = target
            else:
                cut = target
            if cut - cur >= min_samples:
                refined.append((cur, cut))
            cur = cut
        if e - cur >= min_samples:
            refined.append((cur, e))
    return refined


class VADProducerThread(threading.Thread):
    """
    Stage 1 background thread:
    FFmpeg (1h streaming) -> Silero VAD (ONNX, max 20s) -> CPU Mel + Length Bucketing -> Queue 1.
    """

    def __init__(
        self,
        media_path: str,
        total_duration_sec: float,
        engine,
        queue1: queue.Queue,
        cancel_event: threading.Event,
        error_holder: list,
        completed_blocks: Optional[Set[int]] = None,
        block_duration_sec: float = BLOCK_DURATION_SEC,
        max_chunk_sec: float = MAX_VAD_CHUNK_SEC,
        log_cb: LogCB = None,
    ):
        super().__init__(name="Stage1-VAD-Producer", daemon=True)
        self.media_path = media_path
        self.total_duration_sec = max(0.0, float(total_duration_sec))
        self.engine = engine
        self.queue1 = queue1
        self.cancel_event = cancel_event
        self.error_holder = error_holder
        self.completed_blocks = completed_blocks or set()
        self.block_duration_sec = float(block_duration_sec)
        self.max_chunk_sec = float(max_chunk_sec)
        self.log_cb = log_cb
        self.total_speech_segments = 0

    def _log(self, msg: str) -> None:
        if self.log_cb:
            self.log_cb(msg)

    def run(self) -> None:
        try:
            ffmpeg_bin = get_ffmpeg_path()
            self._log("🎙️ [Stage 1] Silero VAD (ONNX) 모델 로드 중...")
            vad_model = load_silero_vad(onnx=True)

            max_samples = int(self.max_chunk_sec * SAMPLE_RATE)
            min_samples = int(MIN_VAD_CHUNK_SEC * SAMPLE_RATE)

            # Determine total blocks (at least 1 even if duration probe returned 0)
            if self.total_duration_sec > 0:
                num_blocks = max(1, int((self.total_duration_sec + self.block_duration_sec - 1e-6) // self.block_duration_sec))
            else:
                num_blocks = 1

            for block_idx in range(num_blocks):
                if self.cancel_event.is_set():
                    break

                block_start = block_idx * self.block_duration_sec
                if self.total_duration_sec > 0:
                    block_dur = min(self.block_duration_sec, max(0.0, self.total_duration_sec - block_start))
                    if block_dur <= 0.05:
                        break
                else:
                    block_dur = 0.0  # read entire file if duration unknown

                if block_idx in self.completed_blocks:
                    self._log(f"⏭️ [Stage 1] 블록 {block_idx + 1}/{num_blocks} 기존 체크포인트 존재 → 스킵")
                    continue

                self._log(
                    f"📥 [Stage 1] 블록 {block_idx + 1}/{num_blocks} FFmpeg PCM 추출 중 "
                    f"({block_start/3600:.1f}h ~ {(block_start + block_dur)/3600:.2f}h)..."
                )
                wav_np = _extract_pcm_block(
                    self.media_path, block_start, block_dur, ffmpeg_bin, self.cancel_event
                )
                if self.cancel_event.is_set():
                    break

                actual_block_dur = len(wav_np) / float(SAMPLE_RATE)
                if len(wav_np) < min_samples:
                    _put_cancellable(
                        self.queue1,
                        BlockEndMarker(block_idx, block_start, block_start + actual_block_dur, 0),
                        self.cancel_event,
                    )
                    continue

                # Silero VAD (ONNX)
                wav_tensor = torch.from_numpy(wav_np)
                raw_ts = get_speech_timestamps(
                    wav_tensor,
                    vad_model,
                    threshold=0.45,
                    sampling_rate=SAMPLE_RATE,
                    min_speech_duration_ms=250,
                    max_speech_duration_s=self.max_chunk_sec,
                    min_silence_duration_ms=300,
                    speech_pad_ms=150,
                    return_seconds=False,
                )
                raw_spans = [(int(t["start"]), int(t["end"])) for t in raw_ts]
                spans = _enforce_max_segment_len(wav_np, raw_spans, max_samples, min_samples)

                self._log(
                    f"✂️ [Stage 1] 블록 {block_idx + 1}/{num_blocks} VAD 완료: "
                    f"발화 {len(spans)}개 추출 (무음/BGM 스킵)"
                )

                # Preprocess Mel features & apply Length Bucketing within the block
                # so GPU receives pure same-bucket batches with minimal padding waste.
                prepared: List[PreparedSegment] = []
                for seg_idx, (s_samp, e_samp) in enumerate(spans):
                    if self.cancel_event.is_set():
                        break
                    seg_wav = wav_np[s_samp:e_samp]
                    f_in, fm_in, n_audio, n_audio_pad = self.engine.preprocess_audio_cpu(seg_wav)
                    if n_audio <= 0:
                        continue
                    prepared.append(
                        PreparedSegment(
                            block_idx=block_idx,
                            block_start_sec=block_start,
                            seg_idx=seg_idx,
                            vad_start_sec=s_samp / float(SAMPLE_RATE),
                            vad_end_sec=e_samp / float(SAMPLE_RATE),
                            f_in=f_in,
                            fm_in=fm_in,
                            n_audio=n_audio,
                            n_audio_pad=n_audio_pad,
                        )
                    )

                if self.cancel_event.is_set():
                    break

                # Length Bucketing: sort by (n_audio_pad, n_audio, seg_idx)
                prepared.sort(key=lambda x: (x.n_audio_pad, x.n_audio, x.seg_idx))
                self.total_speech_segments += len(prepared)

                for seg in prepared:
                    if not _put_cancellable(self.queue1, seg, self.cancel_event):
                        break

                if not self.cancel_event.is_set():
                    _put_cancellable(
                        self.queue1,
                        BlockEndMarker(
                            block_idx=block_idx,
                            block_start_sec=block_start,
                            block_end_sec=block_start + actual_block_dur,
                            total_segments=len(prepared),
                        ),
                        self.cancel_event,
                    )

                # Free block audio buffer immediately
                del wav_np, wav_tensor, prepared

        except Exception as e:
            self.error_holder.append(e)
            self.cancel_event.set()
        finally:
            # Always send sentinel so Stage 2 exits cleanly
            try:
                self.queue1.put(None, timeout=1.0)
            except Exception:
                pass
