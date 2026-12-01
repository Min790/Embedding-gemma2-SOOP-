"""
Stage 2: NVIDIA CUDA GPU Consumer Thread.
- Pulls length-bucketed pinned tensors from Queue 1.
- Auto-calculates optimal batch size from live free VRAM (`get_optimal_batch_size`).
- Runs `Notesoop-STT-Ko-v2` (EmbeddingGemma-2 + Conformer) in `bfloat16` with `non_blocking=True`.
- Automatically recovers from CUDA OOM by clearing cache and halving batch size.
- Offloads compact CPU CTC outputs to Queue 2 immediately.
"""

from __future__ import annotations

import queue
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np
import torch

from .config import MAX_VAD_CHUNK_SEC, SAFETY_MARGIN_GB
from .vad_producer import BlockEndMarker, PreparedSegment
from .vram_manager import OOMAdaptiveBatchRunner, get_optimal_batch_size

LogCB = Optional[Callable[[str], None]]
BatchUpdateCB = Optional[Callable[[int, int, float], None]]  # (batch_size, segments_done, audio_sec_done)


@dataclass
class DecodableSegment:
    block_idx: int
    block_start_sec: float
    seg_idx: int
    vad_start_sec: float
    vad_end_sec: float
    argmax_ids: np.ndarray
    topk_ids: np.ndarray
    topk_lprobs: np.ndarray
    blank_lprobs: np.ndarray
    num_frames: int


def _put_cancellable(q: queue.Queue, item: object, cancel_event: threading.Event) -> bool:
    while not cancel_event.is_set():
        try:
            q.put(item, timeout=0.2)
            return True
        except queue.Full:
            continue
    return False


class GPUConsumerThread(threading.Thread):
    """Stage 2 dedicated GPU inference thread."""

    def __init__(
        self,
        engine,
        queue1: queue.Queue,
        queue2: queue.Queue,
        cancel_event: threading.Event,
        error_holder: list,
        log_cb: LogCB = None,
        progress_cb: BatchUpdateCB = None,
    ):
        super().__init__(name="Stage2-CUDA-Consumer", daemon=True)
        self.engine = engine
        self.queue1 = queue1
        self.queue2 = queue2
        self.cancel_event = cancel_event
        self.error_holder = error_holder
        self.log_cb = log_cb
        self.progress_cb = progress_cb
        self.initial_batch_size = 1
        self.final_batch_size = 1
        self.segments_processed = 0
        self.speech_sec_processed = 0.0

    def _log(self, msg: str) -> None:
        if self.log_cb:
            self.log_cb(msg)

    def run(self) -> None:
        try:
            batch_size = get_optimal_batch_size(
                max_chunk_sec=MAX_VAD_CHUNK_SEC,
                safety_margin_gb=SAFETY_MARGIN_GB,
                model_loaded=True,
            )
            self.initial_batch_size = batch_size
            self.final_batch_size = batch_size
            runner = OOMAdaptiveBatchRunner(initial_batch_size=batch_size, log_cb=self.log_cb)

            if torch.cuda.is_available():
                free_gb = torch.cuda.mem_get_info()[0] / (1024 ** 3)
                self._log(
                    f"🚀 [Stage 2] CUDA 추론 준비 완료 | 여유 VRAM: {free_gb:.2f} GB → 자동 배치: {batch_size}"
                )
            else:
                self._log("⚙️ [Stage 2] CPU 모드 추론 시작 (배치: 1)")

            bucket_queues: Dict[int, List[PreparedSegment]] = defaultdict(list)
            buffered_count = 0

            def _flush_bucket(bucket_key: int) -> None:
                nonlocal buffered_count
                items = bucket_queues.get(bucket_key)
                if not items:
                    return

                # Dynamic batch cap respecting current OOM-adjusted batch_size
                # Also scale gently for very long buckets (20s -> n_audio_pad=512)
                bs_limit = runner.current_batch_size
                if bucket_key > 256:
                    # For max-length 20s chunks, respect exact VRAM budget
                    bs_cap = max(1, bs_limit)
                else:
                    # Shorter chunks use proportionally less activation memory
                    bs_cap = min(64, max(bs_limit, int(bs_limit * (512 / max(bucket_key, 128)))))

                while items and not self.cancel_event.is_set():
                    chunk = items[:bs_cap]
                    del items[:bs_cap]
                    buffered_count -= len(chunk)

                    pre_inputs = [(s.f_in, s.fm_in, s.n_audio, s.n_audio_pad) for s in chunk]
                    outputs = runner.run(pre_inputs, self.engine.infer_same_bucket_batch)
                    self.final_batch_size = runner.current_batch_size

                    for seg, out in zip(chunk, outputs):
                        dec = DecodableSegment(
                            block_idx=seg.block_idx,
                            block_start_sec=seg.block_start_sec,
                            seg_idx=seg.seg_idx,
                            vad_start_sec=seg.vad_start_sec,
                            vad_end_sec=seg.vad_end_sec,
                            argmax_ids=out["argmax_ids"],
                            topk_ids=out["topk_ids"],
                            topk_lprobs=out["topk_lprobs"],
                            blank_lprobs=out["blank_lprobs"],
                            num_frames=out["num_frames"],
                        )
                        if not _put_cancellable(self.queue2, dec, self.cancel_event):
                            return
                        self.segments_processed += 1
                        self.speech_sec_processed += max(0.0, seg.vad_end_sec - seg.vad_start_sec)

                    if self.progress_cb:
                        self.progress_cb(
                            runner.current_batch_size,
                            self.segments_processed,
                            self.speech_sec_processed,
                        )

            def _flush_all_buckets() -> None:
                for k in sorted(list(bucket_queues.keys())):
                    if self.cancel_event.is_set():
                        break
                    _flush_bucket(k)
                bucket_queues.clear()

            while not self.cancel_event.is_set():
                try:
                    item = self.queue1.get(timeout=0.2)
                except queue.Empty:
                    continue

                if item is None:
                    _flush_all_buckets()
                    break

                if isinstance(item, BlockEndMarker):
                    _flush_all_buckets()
                    _put_cancellable(self.queue2, item, self.cancel_event)
                    continue

                assert isinstance(item, PreparedSegment)
                bucket_queues[item.n_audio_pad].append(item)
                buffered_count += 1

                if len(bucket_queues[item.n_audio_pad]) >= runner.current_batch_size:
                    _flush_bucket(item.n_audio_pad)
                elif buffered_count >= max(runner.current_batch_size * 3, 24):
                    fullest = max(bucket_queues.keys(), key=lambda k: len(bucket_queues[k]))
                    _flush_bucket(fullest)

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

        except Exception as e:
            self.error_holder.append(e)
            self.cancel_event.set()
        finally:
            try:
                self.queue2.put(None, timeout=1.0)
            except Exception:
                pass
