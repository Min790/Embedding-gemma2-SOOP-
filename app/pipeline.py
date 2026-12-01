"""
End-to-end 3-Stage NVIDIA CUDA Timeline Analysis Pipeline Orchestrator.
Coordinates:
  - Optional lowest-quality/audio-only URL download
  - Notesoop-STT-Ko-v2 model caching/loading
  - Stage 1 (CPU VAD Producer) -> Queue 1 -> Stage 2 (CUDA Consumer) -> Queue 2 -> Stage 3 (CPU ProcessPool)
  - 1-hour checkpoint resume & final export (.txt / .srt / .json)
"""

from __future__ import annotations

import os
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set

from .config import (
    BLOCK_DURATION_SEC,
    DOWNLOADS_DIR,
    OUTPUTS_DIR,
    get_ffmpeg_path,
    probe_media_duration,
    sanitize_name,
    setup_portable_env,
)
from .downloader import (
    DownloadCancelled,
    MediaDownloader,
    merge_media_parts_audio,
    sort_part_paths,
    strip_part_suffix,
)
from .exporter import export_all_formats, load_block_checkpoint
from .gpu_consumer import GPUConsumerThread
from .model_loader import NotesoopSTTEngine
from .postprocessor import PostProcessorThread
from .vad_producer import VADProducerThread

LogCB = Optional[Callable[[str], None]]
StatusCB = Optional[Callable[[float, str], None]]
SentencesCB = Optional[Callable[[List[dict]], None]]


@dataclass
class PipelineResult:
    title: str
    source_path: str
    duration_sec: float
    elapsed_sec: float
    sentences: List[dict]
    output_dir: Path
    exported_files: Dict[str, Path]
    initial_batch_size: int
    final_batch_size: int


class TimelinePipeline:
    """High-level controller holding a reusable STT engine across runs."""

    def __init__(self):
        setup_portable_env()
        self._engine: Optional[NotesoopSTTEngine] = None
        self._engine_lock = threading.Lock()

    def ensure_engine(self, log_cb: LogCB = None) -> NotesoopSTTEngine:
        with self._engine_lock:
            if self._engine is None:
                self._engine = NotesoopSTTEngine(device="auto", log_cb=log_cb)
            else:
                self._engine.log_cb = log_cb
            return self._engine

    def run(
        self,
        url_or_path: str,
        is_url: bool,
        output_root: Optional[Path] = None,
        delete_downloaded: bool = True,
        resume_checkpoints: bool = True,
        cancel_event: Optional[threading.Event] = None,
        log_cb: LogCB = None,
        status_cb: StatusCB = None,
        on_sentences_cb: SentencesCB = None,
    ) -> PipelineResult:
        cancel = cancel_event or threading.Event()
        out_root = Path(output_root or OUTPUTS_DIR)
        out_root.mkdir(parents=True, exist_ok=True)

        def _log(msg: str) -> None:
            if log_cb:
                log_cb(msg)

        def _status(pct: float, msg: str) -> None:
            if status_cb:
                status_cb(pct, msg)

        downloaded_temp_file: Optional[str] = None
        t_start_all = time.time()

        try:
            # ----------------------------------------------------------
            # Step 0: Resolve local media file (download lowest if URL)
            # ----------------------------------------------------------
            if is_url:
                _status(2.0, "1/3 링크 최저화질/오디오 다운로드 중...")
                dl = MediaDownloader(
                    save_dir=DOWNLOADS_DIR,
                    thread_count=8,
                    log_cb=_log,
                    progress_cb=lambda p, m: _status(min(25.0, p * 0.25), f"1/3 {m}"),
                    cancel_event=cancel,
                )
                media_path, clean_title = dl.download_lowest_for_analysis(url_or_path)
                downloaded_temp_file = media_path
            else:
                # Support either a single local path or multiple ` | `-separated part files
                local_parts = [p.strip() for p in url_or_path.split("|") if p.strip()]
                for lp in local_parts:
                    if not os.path.exists(lp):
                        raise FileNotFoundError(f"로컬 파일을 찾을 수 없습니다: {lp}")

                if len(local_parts) > 1:
                    local_parts = sort_part_paths(local_parts)
                    _status(2.0, f"1/3 로컬 분할 파일 {len(local_parts)}개 병합 중...")
                    _log(f"📂 로컬 분할 파일 {len(local_parts)}개 선택됨 → 연속 오디오로 병합 후 분석합니다.")
                    media_path, clean_title = merge_media_parts_audio(
                        part_paths=local_parts,
                        out_dir=DOWNLOADS_DIR,
                        base_title=strip_part_suffix(Path(local_parts[0]).stem),
                        delete_parts=False,  # Never delete user's original local files!
                        log_cb=_log,
                        progress_cb=lambda p, m: _status(min(20.0, p * 0.20), f"1/3 {m}"),
                        cancel_event=cancel,
                    )
                    # Only clean up the temporary merged .m4a if delete_downloaded is checked
                    downloaded_temp_file = media_path
                else:
                    media_path = os.path.abspath(local_parts[0])
                    clean_title = sanitize_name(strip_part_suffix(Path(media_path).stem))
                    _log(f"📂 로컬 파일 선택됨: {media_path}")

            if cancel.is_set():
                raise DownloadCancelled("작업이 중단되었습니다.")

            # Probe media duration
            ffmpeg_bin = get_ffmpeg_path()
            duration_sec = probe_media_duration(media_path, ffmpeg_path=ffmpeg_bin)
            if duration_sec > 0:
                _log(f"⏱️ 영상 총 길이: {duration_sec / 60:.1f}분 ({duration_sec:.1f}초)")
            else:
                _log("⏱️ 영상 길이를 사전 감지할 수 없어 단일 스트림으로 처리합니다.")

            # Prepare output & checkpoint directories
            job_out_dir = out_root / clean_title
            ckpt_dir = job_out_dir / "checkpoints"
            job_out_dir.mkdir(parents=True, exist_ok=True)
            ckpt_dir.mkdir(parents=True, exist_ok=True)

            # Load previously completed 1-hour checkpoints if resume enabled
            num_blocks = (
                max(1, int((duration_sec + BLOCK_DURATION_SEC - 1e-6) // BLOCK_DURATION_SEC))
                if duration_sec > 0
                else 1
            )
            completed_blocks: Set[int] = set()
            all_block_sentences: Dict[int, List[dict]] = {}
            if resume_checkpoints:
                for b_idx in range(num_blocks):
                    loaded = load_block_checkpoint(ckpt_dir, b_idx)
                    if loaded is not None:
                        completed_blocks.add(b_idx)
                        all_block_sentences[b_idx] = loaded
                if completed_blocks:
                    _log(f"♻️ 기존 체크포인트 {len(completed_blocks)}/{num_blocks}개 블록 복원 완료")
                    if on_sentences_cb:
                        merged_prev = _merge_ordered_blocks(all_block_sentences)
                        on_sentences_cb(merged_prev)

            # ----------------------------------------------------------
            # Step 1: Load / reuse Notesoop-STT-Ko-v2 engine
            # ----------------------------------------------------------
            base_pct = 25.0 if is_url else 5.0
            _status(base_pct, "2/3 Notesoop-STT-Ko-v2 모델 준비 중...")
            engine = self.ensure_engine(log_cb=_log)

            if cancel.is_set():
                raise DownloadCancelled("작업이 중단되었습니다.")

            # ----------------------------------------------------------
            # Step 2: Run 3-Stage Async Pipeline
            # ----------------------------------------------------------
            t_infer_start = time.time()
            _status(base_pct + 5.0, "3/3 3-Stage CUDA 비동기 파이프라인 가동 중...")

            q1: queue.Queue = queue.Queue(maxsize=96)
            q2: queue.Queue = queue.Queue(maxsize=128)
            error_holder: list = []

            blocks_done_count = [len(completed_blocks)]

            def _on_gpu_progress(bs: int, seg_done: int, speech_sec: float) -> None:
                elapsed = max(0.01, time.time() - t_infer_start)
                if duration_sec > 0:
                    block_frac = blocks_done_count[0] / float(num_blocks)
                    speech_frac = min(0.95, speech_sec / max(duration_sec, 1.0))
                    frac = max(block_frac, speech_frac * 0.92)
                else:
                    frac = 0.5
                pct = (base_pct + 5.0) + frac * (95.0 - (base_pct + 5.0))
                speed_x = speech_sec / elapsed
                _status(
                    min(98.0, pct),
                    f"3/3 CUDA 분석 중 (배치 {bs} · 세그먼트 {seg_done}개 · 발화 {speed_x:.1f}x 속도)",
                )

            def _on_block_done(block_idx: int, sents: List[dict]) -> None:
                all_block_sentences[block_idx] = sents
                blocks_done_count[0] = len(all_block_sentences)
                if on_sentences_cb:
                    on_sentences_cb(_merge_ordered_blocks(all_block_sentences))

            stage1 = VADProducerThread(
                media_path=media_path,
                total_duration_sec=duration_sec,
                engine=engine,
                queue1=q1,
                cancel_event=cancel,
                error_holder=error_holder,
                completed_blocks=completed_blocks,
                log_cb=_log,
            )
            stage2 = GPUConsumerThread(
                engine=engine,
                queue1=q1,
                queue2=q2,
                cancel_event=cancel,
                error_holder=error_holder,
                log_cb=_log,
                progress_cb=_on_gpu_progress,
            )
            stage3 = PostProcessorThread(
                queue2=q2,
                tokenizer_path=engine.tokenizer_path,
                lm_path=engine.lm_path,
                notesoop_src_dir=engine.repo_dir / "src",
                checkpoint_dir=ckpt_dir,
                cancel_event=cancel,
                error_holder=error_holder,
                log_cb=_log,
                block_done_cb=_on_block_done,
            )

            stage1.start()
            stage2.start()
            stage3.start()

            stage1.join()
            stage2.join()
            stage3.join()

            if error_holder:
                raise error_holder[0]
            if cancel.is_set():
                raise DownloadCancelled("작업이 중단되었습니다.")

            # Merge all blocks in order and export final files
            final_sentences = _merge_ordered_blocks(all_block_sentences)
            elapsed_total = time.time() - t_start_all
            elapsed_infer = time.time() - t_infer_start

            metadata = {
                "title": clean_title,
                "source": url_or_path,
                "duration_sec": round(duration_sec, 2),
                "analysis_elapsed_sec": round(elapsed_infer, 2),
                "realtime_factor": round(elapsed_infer / max(duration_sec, 0.01), 4) if duration_sec > 0 else 0.0,
                "device": engine.dev_str,
                "kenlm_enabled": engine.kenlm_available,
                "initial_batch_size": stage2.initial_batch_size,
                "final_batch_size": stage2.final_batch_size,
            }
            exported = export_all_formats(job_out_dir, clean_title, final_sentences, metadata=metadata)

            speed_msg = (
                f"{duration_sec / max(elapsed_infer, 0.01):.1f}x 실시간"
                if duration_sec > 0
                else f"{elapsed_infer:.1f}초"
            )
            _log(
                f"🎉 타임라인 분석 완료! 총 {len(final_sentences)}개 문장 | "
                f"소요 {elapsed_infer:.1f}초 ({speed_msg}) | 저장: {job_out_dir}"
            )
            _status(100.0, f"✅ 완료! ({len(final_sentences)}개 문장 · {elapsed_infer:.1f}초)")

            return PipelineResult(
                title=clean_title,
                source_path=media_path,
                duration_sec=duration_sec,
                elapsed_sec=elapsed_total,
                sentences=final_sentences,
                output_dir=job_out_dir,
                exported_files=exported,
                initial_batch_size=stage2.initial_batch_size,
                final_batch_size=stage2.final_batch_size,
            )

        finally:
            if downloaded_temp_file and delete_downloaded and os.path.exists(downloaded_temp_file):
                try:
                    os.remove(downloaded_temp_file)
                    _log(f"🧹 임시 다운로드 파일 자동 삭제 완료: {os.path.basename(downloaded_temp_file)}")
                except Exception as e:
                    _log(f"⚠️ 임시 다운로드 파일 삭제 실패: {e}")


def _merge_ordered_blocks(block_map: Dict[int, List[dict]]) -> List[dict]:
    merged: List[dict] = []
    for idx in sorted(block_map.keys()):
        merged.extend(block_map[idx])
    return merged
