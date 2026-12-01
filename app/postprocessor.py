"""
Stage 3: CPU Multiprocessing Post-Processor.
- Uses `ProcessPoolExecutor` (50~70% of CPU cores) to avoid Python GIL bottlenecks.
- Performs KenLM 5-gram Beam Search (when installed, else fast CTC greedy fallback)
  plus exact CTC frame-offset word timestamp extraction.
- Converts relative timestamps to absolute timeline coordinates:
  `abs_time = block_start_sec + vad_start_sec + ctc_offset_sec`.
- Uses `kiwipiepy` to segment continuous speech into clean sentences with accurate
  sentence-level start & end timestamps, saving 1-hour checkpoints (.json/.srt).
"""

from __future__ import annotations

import difflib
import os
import queue
import re
import sys
import threading
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .exporter import save_block_checkpoint
from .gpu_consumer import DecodableSegment
from .vad_producer import BlockEndMarker

LogCB = Optional[Callable[[str], None]]
BlockDoneCB = Optional[Callable[[int, List[dict]], None]]

# ----------------------------------------------------------------------
# Top-level worker globals (Windows `spawn` multiprocessing safe)
# ----------------------------------------------------------------------
_W_SP = None
_W_KENLM_DECODER = None
_W_BLANK_ID = 0
_W_UNK_ID = 1


def _worker_init(tokenizer_path: str, lm_path: str, notesoop_src_dir: str) -> None:
    """Initialize SentencePiece & optional KenLM once per worker process."""
    global _W_SP, _W_KENLM_DECODER
    import sentencepiece as spm

    # Read bytes via Python to avoid SentencePiece C++ Unicode path issues on Windows
    tok_bytes = Path(tokenizer_path).read_bytes()
    sp = spm.SentencePieceProcessor()
    sp.load_from_serialized_proto(tok_bytes)
    _W_SP = sp

    _W_KENLM_DECODER = None
    if lm_path and os.path.exists(lm_path):
        try:
            import kenlm  # noqa: F401
            if notesoop_src_dir and notesoop_src_dir not in sys.path:
                sys.path.insert(0, notesoop_src_dir)
            from dataset import SentencePieceCTCTokenizer
            from decoder import KenLMBeamSearchDecoder

            tok = SentencePieceCTCTokenizer(model_bytes=tok_bytes)
            _W_KENLM_DECODER = KenLMBeamSearchDecoder(
                tokenizer=tok,
                lm_path=lm_path,
                beam_size=16,
                alpha=0.18,
                beta=0.35,
            )
        except Exception:
            _W_KENLM_DECODER = None


def _extract_ctc_word_timestamps(
    argmax_ids: np.ndarray,
    seg_abs_start: float,
    seg_dur: float,
) -> List[dict]:
    """
    Extract word-level timestamps directly from CTC argmax frame emissions.
    SentencePiece BPE word boundaries start with `▁` (U+2581).
    """
    sp = _W_SP
    T = int(len(argmax_ids))
    if sp is None or T == 0 or seg_dur <= 0:
        return []

    sec_per_frame = seg_dur / float(T)

    # 1. Collapse consecutive identical frames & skip blank/unk
    token_spans: List[Tuple[int, int, int]] = []  # (tid, start_f, end_f)
    prev_tid = -1
    for t in range(T):
        tid = int(argmax_ids[t])
        if tid == prev_tid:
            if tid != _W_BLANK_ID and tid != _W_UNK_ID and token_spans:
                pt, ps, _ = token_spans[-1]
                token_spans[-1] = (pt, ps, t + 1)
            continue
        prev_tid = tid
        if tid != _W_BLANK_ID and tid != _W_UNK_ID:
            token_spans.append((tid, t, t + 1))

    if not token_spans:
        return []

    # 2. Group BPE pieces into words using SentencePiece word-start marker `▁`
    words: List[dict] = []
    cur_tids: List[int] = []
    cur_sf: int = 0
    cur_ef: int = 0

    def _flush_word() -> None:
        if not cur_tids:
            return
        w_text = sp.decode_ids(cur_tids).strip()
        if w_text:
            abs_s = seg_abs_start + cur_sf * sec_per_frame
            abs_e = seg_abs_start + max(cur_ef, cur_sf + 1) * sec_per_frame
            words.append(
                {
                    "word": w_text,
                    "start": round(abs_s, 3),
                    "end": round(abs_e, 3),
                }
            )

    for tid, sf, ef in token_spans:
        piece = sp.id_to_piece(tid)
        if piece.startswith("\u2581") and cur_tids:
            _flush_word()
            cur_tids = [tid]
            cur_sf = sf
            cur_ef = ef
        else:
            if not cur_tids:
                cur_sf = sf
            cur_tids.append(tid)
            cur_ef = ef

    _flush_word()
    return words


def _align_rescored_text_to_words(rescored_text: str, ctc_words: List[dict], seg_start: float, seg_end: float) -> List[dict]:
    """
    Align KenLM-rescored text words onto CTC frame-offset timestamps using SequenceMatcher.
    Preserves KenLM spelling accuracy while keeping sub-second CTC word timestamps.
    """
    new_tokens = [w for w in rescored_text.strip().split() if w]
    if not new_tokens:
        return []
    if not ctc_words:
        dur = max(0.1, seg_end - seg_start)
        step = dur / len(new_tokens)
        return [
            {
                "word": w,
                "start": round(seg_start + i * step, 3),
                "end": round(seg_start + (i + 1) * step, 3),
            }
            for i, w in enumerate(new_tokens)
        ]

    old_tokens = [w["word"] for w in ctc_words]
    if new_tokens == old_tokens:
        return ctc_words

    matcher = difflib.SequenceMatcher(None, old_tokens, new_tokens)
    aligned: List[dict] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for oi, nj in zip(range(i1, i2), range(j1, j2)):
                aligned.append(
                    {
                        "word": new_tokens[nj],
                        "start": ctc_words[oi]["start"],
                        "end": ctc_words[oi]["end"],
                    }
                )
        elif tag in ("replace", "insert"):
            count = j2 - j1
            if count <= 0:
                continue
            if i2 > i1:
                span_s = ctc_words[i1]["start"]
                span_e = ctc_words[i2 - 1]["end"]
            else:
                span_s = ctc_words[i1 - 1]["end"] if i1 > 0 else seg_start
                span_e = ctc_words[i1]["start"] if i1 < len(ctc_words) else seg_end
            if span_e <= span_s:
                span_e = span_s + 0.1 * count
            step = (span_e - span_s) / count
            for k, nj in enumerate(range(j1, j2)):
                aligned.append(
                    {
                        "word": new_tokens[nj],
                        "start": round(span_s + k * step, 3),
                        "end": round(span_s + (k + 1) * step, 3),
                    }
                )
    return aligned


def _decode_segment_worker(payload: tuple) -> dict:
    """Top-level multiprocessing worker function for decoding a single VAD segment."""
    (
        block_idx,
        block_start_sec,
        seg_idx,
        vad_start_sec,
        vad_end_sec,
        argmax_ids,
        topk_ids,
        topk_lprobs,
        blank_lprobs,
    ) = payload

    seg_abs_start = block_start_sec + vad_start_sec
    seg_abs_end = block_start_sec + vad_end_sec
    seg_dur = max(0.01, vad_end_sec - vad_start_sec)

    ctc_words = _extract_ctc_word_timestamps(argmax_ids, seg_abs_start, seg_dur)

    # If KenLM is available, rescore via 5-gram beam search and align timestamps
    if _W_KENLM_DECODER is not None:
        try:
            rescored = _W_KENLM_DECODER.decode_topk(
                topk_ids,
                topk_lprobs,
                blank_lprobs,
                beam_size=16,
                alpha=0.18,
                beta=0.35,
            )
            if rescored and rescored.strip():
                ctc_words = _align_rescored_text_to_words(
                    rescored, ctc_words, seg_abs_start, seg_abs_end
                )
        except Exception:
            pass

    text = " ".join(w["word"] for w in ctc_words).strip()
    return {
        "block_idx": block_idx,
        "seg_idx": seg_idx,
        "abs_start": round(seg_abs_start, 3),
        "abs_end": round(seg_abs_end, 3),
        "text": text,
        "words": ctc_words,
    }


def _build_sentences_with_kiwi(kiwi, decoded_segments: List[dict], pause_break_sec: float = 2.5) -> List[dict]:
    """
    Merge consecutive decoded segments into utterance runs (splitting on >2.5s pauses),
    run `kiwipiepy` sentence segmentation, and map each sentence to exact word start/end times.
    """
    valid = [s for s in decoded_segments if s.get("words")]
    valid.sort(key=lambda s: (s["abs_start"], s["seg_idx"]))
    if not valid:
        return []

    # Group contiguous speech into runs separated by natural pauses (> pause_break_sec)
    runs: List[List[dict]] = []
    cur_run: List[dict] = []
    prev_end: Optional[float] = None

    for seg in valid:
        if prev_end is not None and (seg["abs_start"] - prev_end) > pause_break_sec and cur_run:
            runs.append(cur_run)
            cur_run = []
        cur_run.extend(seg["words"])
        prev_end = seg["abs_end"]
    if cur_run:
        runs.append(cur_run)

    sentences: List[dict] = []
    for run_words in runs:
        # Build character offset map -> word index
        parts: List[str] = []
        char_spans: List[Tuple[int, int, int]] = []  # (char_start, char_end, word_idx)
        cursor = 0
        for wi, wobj in enumerate(run_words):
            w = wobj["word"].strip()
            if not w:
                continue
            if parts:
                parts.append(" ")
                cursor += 1
            c_start = cursor
            parts.append(w)
            cursor += len(w)
            char_spans.append((c_start, cursor, wi))

        full_text = "".join(parts).strip()
        if not full_text:
            continue

        try:
            kiwi_sents = kiwi.split_into_sents(full_text)
        except Exception:
            kiwi_sents = []

        if not kiwi_sents:
            sentences.append(
                {
                    "start": run_words[0]["start"],
                    "end": run_words[-1]["end"],
                    "text": full_text,
                    "words": run_words,
                }
            )
            continue

        for ks in kiwi_sents:
            s_text = ks.text.strip()
            if not s_text:
                continue
            s_c0, s_c1 = ks.start, ks.end
            matched_words = [
                run_words[wi]
                for (w_c0, w_c1, wi) in char_spans
                if w_c1 > s_c0 and w_c0 < s_c1
            ]
            if not matched_words:
                # Fallback to nearest word
                matched_words = [run_words[0]]
            sentences.append(
                {
                    "start": matched_words[0]["start"],
                    "end": matched_words[-1]["end"],
                    "text": re.sub(r"\s+", " ", s_text),
                    "words": matched_words,
                }
            )

    return sentences


class PostProcessorThread(threading.Thread):
    """
    Stage 3 coordinator thread managing a `ProcessPoolExecutor` (50~70% CPU cores)
    for parallel CTC/KenLM decoding, `kiwipiepy` sentence segmentation, and 1-hour checkpoints.
    """

    def __init__(
        self,
        queue2: queue.Queue,
        tokenizer_path: Path,
        lm_path: Path,
        notesoop_src_dir: Path,
        checkpoint_dir: Path,
        cancel_event: threading.Event,
        error_holder: list,
        log_cb: LogCB = None,
        block_done_cb: BlockDoneCB = None,
    ):
        super().__init__(name="Stage3-CPU-PostProcessor", daemon=True)
        self.queue2 = queue2
        self.tokenizer_path = str(tokenizer_path)
        self.lm_path = str(lm_path)
        self.notesoop_src_dir = str(notesoop_src_dir)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.cancel_event = cancel_event
        self.error_holder = error_holder
        self.log_cb = log_cb
        self.block_done_cb = block_done_cb
        self.block_results: Dict[int, List[dict]] = {}

    def _log(self, msg: str) -> None:
        if self.log_cb:
            self.log_cb(msg)

    def run(self) -> None:
        try:
            from kiwipiepy import Kiwi

            cpu_cnt = os.cpu_count() or 4
            num_workers = max(1, min(cpu_cnt - 1, int(round(cpu_cnt * 0.6))))
            self._log(f"🧠 [Stage 3] 후처리 프로세스 풀 가동 ({num_workers} 워커 / CPU {cpu_cnt}코어) + kiwipiepy 준비 중...")
            kiwi = Kiwi()

            pending_by_block: Dict[int, List[Future]] = {}

            def _finalize_block(marker: BlockEndMarker) -> None:
                futs = pending_by_block.pop(marker.block_idx, [])
                decoded_segs = [f.result() for f in futs]
                sentences = _build_sentences_with_kiwi(kiwi, decoded_segs)
                self.block_results[marker.block_idx] = sentences
                save_block_checkpoint(
                    self.checkpoint_dir,
                    marker.block_idx,
                    marker.block_start_sec,
                    marker.block_end_sec,
                    sentences,
                )
                self._log(
                    f"💾 [Stage 3] 블록 {marker.block_idx + 1} 완료 → "
                    f"문장 {len(sentences)}개 체크포인트 저장 (.json/.srt)"
                )
                if self.block_done_cb:
                    self.block_done_cb(marker.block_idx, sentences)

            with ProcessPoolExecutor(
                max_workers=num_workers,
                initializer=_worker_init,
                initargs=(self.tokenizer_path, self.lm_path, self.notesoop_src_dir),
            ) as pool:
                while not self.cancel_event.is_set():
                    try:
                        item = self.queue2.get(timeout=0.2)
                    except queue.Empty:
                        continue

                    if item is None:
                        break

                    if isinstance(item, BlockEndMarker):
                        _finalize_block(item)
                        continue

                    assert isinstance(item, DecodableSegment)
                    payload = (
                        item.block_idx,
                        item.block_start_sec,
                        item.seg_idx,
                        item.vad_start_sec,
                        item.vad_end_sec,
                        item.argmax_ids,
                        item.topk_ids,
                        item.topk_lprobs,
                        item.blank_lprobs,
                    )
                    fut = pool.submit(_decode_segment_worker, payload)
                    pending_by_block.setdefault(item.block_idx, []).append(fut)

        except Exception as e:
            self.error_holder.append(e)
            self.cancel_event.set()
