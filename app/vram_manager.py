"""VRAM-based dynamic batch sizing and OOM fallback manager."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, TypeVar

import torch

T = TypeVar("T")
R = TypeVar("R")


def get_optimal_batch_size(
    max_chunk_sec: float = 20.0,
    safety_margin_gb: float = 1.5,
    model_loaded: bool = True,
) -> int:
    """
    Compute optimal GPU batch size from currently available free VRAM.
    - Reserves `safety_margin_gb` (plus ~1.6GB if model weights are not loaded yet).
    - Estimates ~0.22GB per 20-second audio sample in FP16/BF16.
    - Aligns down to a multiple of 4 (min 4, max 64) for Tensor Core efficiency.
    """
    if not torch.cuda.is_available():
        return 1

    free_bytes, _ = torch.cuda.mem_get_info()
    free_gb = free_bytes / (1024 ** 3)

    margin = safety_margin_gb if model_loaded else (safety_margin_gb + 1.6)
    usable_gb = max(0.0, free_gb - margin)

    mem_per_sample_gb = 0.22 * (max_chunk_sec / 20.0)
    raw_batch = int(usable_gb / max(mem_per_sample_gb, 1e-4))

    optimal_batch = max(4, min(64, (raw_batch // 4) * 4))
    return optimal_batch


def get_gpu_info(model_loaded: bool = False) -> Dict[str, object]:
    """Return a summary of CUDA availability, GPU model, VRAM, and recommended batch."""
    if not torch.cuda.is_available():
        return {
            "available": False,
            "name": "CPU Only",
            "total_gb": 0.0,
            "free_gb": 0.0,
            "bf16_supported": False,
            "optimal_batch": 1,
        }

    free_b, total_b = torch.cuda.mem_get_info()
    name = torch.cuda.get_device_name(0)
    bf16_ok = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
    return {
        "available": True,
        "name": name,
        "total_gb": total_b / (1024 ** 3),
        "free_gb": free_b / (1024 ** 3),
        "bf16_supported": bf16_ok,
        "optimal_batch": get_optimal_batch_size(model_loaded=model_loaded),
    }


class OOMAdaptiveBatchRunner:
    """
    Executes a batched GPU callable with automatic CUDA OOM recovery.
    If `torch.cuda.OutOfMemoryError` occurs, empties CUDA cache, halves
    `current_batch_size = max(1, current_batch_size // 2)`, and retries cleanly.
    """

    def __init__(
        self,
        initial_batch_size: int,
        log_cb: Optional[Callable[[str], None]] = None,
    ):
        self.current_batch_size = max(1, int(initial_batch_size))
        self.log_cb = log_cb

    def run(self, items: List[T], fn: Callable[[List[T]], List[R]]) -> List[R]:
        if not items:
            return []

        outputs: List[R] = []
        idx = 0
        n = len(items)

        while idx < n:
            bs = max(1, min(self.current_batch_size, n - idx))
            sub = items[idx : idx + bs]
            try:
                res = fn(sub)
                outputs.extend(res)
                idx += bs
            except torch.cuda.OutOfMemoryError:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if bs <= 1:
                    raise
                new_bs = max(1, bs // 2)
                self.current_batch_size = new_bs
                if self.log_cb:
                    self.log_cb(
                        f"⚠️ CUDA VRAM 부족(OOM) 감지 → 캐시 정리 후 배치 사이즈 {bs} → {new_bs}로 자동 축소 재시도"
                    )
        return outputs
