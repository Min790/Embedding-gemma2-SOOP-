"""
Model loader for Phsoft-ai/Notesoop-STT-Ko-v2 + google/embeddinggemma-2.
Automatically downloads missing model files into the portable `models/` directory,
loads the Conformer CTC Reader + EmbeddingGemma-2 Audio Tower on CUDA (bfloat16) or CPU,
and exposes tokenizer/KenLM status.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Callable, Optional, Tuple

import torch
from huggingface_hub import snapshot_download

from .config import (
    EMBEDDING_GEMMA_REPO_ID,
    NOTESOOP_DIR,
    NOTESOOP_REPO_ID,
    PROJECT_ROOT,
    setup_portable_env,
)

LogCB = Optional[Callable[[str], None]]


def _sync_prebuilt_beam_dll() -> None:
    """Copy bundled Windows fast_beam_search_v3.dll into Notesoop src/ if present."""
    src_dll = PROJECT_ROOT / "prebuilt" / "fast_beam_search_v3.dll"
    dst_dll = NOTESOOP_DIR / "src" / "fast_beam_search_v3.dll"
    if src_dll.exists() and dst_dll.parent.exists() and not dst_dll.exists():
        try:
            shutil.copy2(src_dll, dst_dll)
        except Exception:
            pass


def ensure_notesoop_repo(log_cb: LogCB = None) -> Path:
    """Ensure Phsoft-ai/Notesoop-STT-Ko-v2 exists locally inside models/."""
    setup_portable_env()
    ckpt_path = NOTESOOP_DIR / "checkpoints" / "NoteSoop_stt_v2_best.pt"
    src_model = NOTESOOP_DIR / "src" / "model.py"

    if ckpt_path.exists() and src_model.exists():
        _sync_prebuilt_beam_dll()
        return NOTESOOP_DIR

    if log_cb:
        log_cb("⬇️ Notesoop-STT-Ko-v2 모델 다운로드 중 (최초 1회)...")
    NOTESOOP_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=NOTESOOP_REPO_ID,
        local_dir=str(NOTESOOP_DIR),
        ignore_patterns=["assets/*", "*.dylib", "sample_audio.wav", "TECHNICAL_REPORT_v2.md"],
    )
    _sync_prebuilt_beam_dll()
    if log_cb:
        log_cb(f"✅ Notesoop-STT-Ko-v2 준비 완료: {NOTESOOP_DIR}")
    return NOTESOOP_DIR


def _ensure_sys_path(repo_dir: Path) -> None:
    src_dir = str(repo_dir / "src")
    root_dir = str(repo_dir)
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    if root_dir not in sys.path:
        sys.path.insert(0, root_dir)


def check_kenlm_available() -> bool:
    try:
        import kenlm  # noqa: F401
        return True
    except Exception:
        return False


class NotesoopSTTEngine:
    """
    Wrapper around Notesoop-STT-Ko-v2 optimized for 3-Stage NVIDIA CUDA pipelining:
    - Exposes `extractor.preprocess_audio_cpu(wav)` for Stage 1 (CPU thread)
    - Exposes `infer_same_bucket_batch(batch_items)` for Stage 2 (CUDA bfloat16 thread)
    - Exposes tokenizer/lm paths for Stage 3 (ProcessPoolExecutor workers)
    """

    def __init__(
        self,
        device: str = "auto",
        log_cb: LogCB = None,
    ):
        setup_portable_env()
        self.log_cb = log_cb
        self.repo_dir = ensure_notesoop_repo(log_cb=log_cb)
        _ensure_sys_path(self.repo_dir)

        if device == "auto":
            self.dev_str = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.dev_str = device
        self.device = torch.device(self.dev_str)
        self.use_bf16 = (
            self.device.type == "cuda"
            and bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
        )
        self.amp_dtype = torch.bfloat16 if self.use_bf16 else torch.float16

        from model import EmbeddingGemmaCTCReader
        from step2_extract_features import GenuineAudioFeatureExtractor

        ckpt_path = self.repo_dir / "checkpoints" / "NoteSoop_stt_v2_best.pt"
        self.tokenizer_path = self.repo_dir / "tokenizer" / "ko_bpe_2048.model"
        self.lm_path = self.repo_dir / "lm" / "ko_bpe_2048_lm.bin"
        self.kenlm_available = check_kenlm_available() and self.lm_path.exists()

        self._log(f"📦 Notesoop-STT-Ko-v2 체크포인트 로드 중 ({self.dev_str.upper()})...")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state_dict = ckpt.get("model_state_dict", ckpt)

        # Ensure tokenizer file exists on disk for ProcessPool workers
        if not self.tokenizer_path.exists():
            tok_bytes = ckpt.get("tokenizer_bpe_bytes") or ckpt.get("tokenizer_model")
            if tok_bytes:
                self.tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
                self.tokenizer_path.write_bytes(tok_bytes)

        vb_model = state_dict.get("ctc_head.vector_bank")
        if vb_model is None:
            raise ValueError("체크포인트에 ctc_head.vector_bank가 없습니다.")

        d_model = state_dict["reader.input_proj.weight"].shape[0] if "reader.input_proj.weight" in state_dict else 384
        input_dim = state_dict["reader.input_proj.weight"].shape[1] if "reader.input_proj.weight" in state_dict else 256
        detected_layers = len(
            [k for k in state_dict.keys() if k.startswith("reader.layers.") and k.endswith(".final_norm.weight")]
        )
        num_layers = detected_layers if detected_layers > 0 else 10
        dim_feedforward = (
            state_dict["reader.layers.0.ffn1.0.weight"].shape[0]
            if "reader.layers.0.ffn1.0.weight" in state_dict
            else 1536
        )
        nhead = d_model // 64
        output_dim = vb_model.shape[1] if hasattr(vb_model, "shape") else 256

        self.reader = EmbeddingGemmaCTCReader(
            input_dim=input_dim,
            output_dim=output_dim,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=0.0,
            init_temperature=0.05,
            vector_bank=vb_model,
            use_spec_augment=False,
            trainable_vector_bank=False,
        ).to(self.device)
        self.reader.load_state_dict(state_dict, strict=False)
        self.reader.eval()

        if hasattr(self.reader, "enable_fastpath"):
            self.reader.enable_fastpath(self.device)
        elif self.device.type == "cuda":
            self.reader = self.reader.to(dtype=self.amp_dtype)

        self._log("🎵 Google EmbeddingGemma-2 300M 오디오 타워 로드 중 (최초 실행 시 자동 다운로드)...")
        self.extractor = GenuineAudioFeatureExtractor(
            device=self.device,
            model_name=EMBEDDING_GEMMA_REPO_ID,
        )

        mode_txt = "KenLM 5-gram + CTC" if self.kenlm_available else "CTC Beam/Greedy (KenLM 미설치 Fallback)"
        self._log(f"✅ 모델 로드 완료 | 디바이스: {self.dev_str.upper()} ({'BF16' if self.use_bf16 else 'FP16/FP32'}) | 디코더: {mode_txt}")

    def _log(self, msg: str) -> None:
        if self.log_cb:
            self.log_cb(msg)

    def preprocess_audio_cpu(self, wav_np) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
        """CPU Mel-spectrogram + 64-token bucket padding (Stage 1 thread-safe)."""
        f_in, fm_in, n_audio, n_audio_pad = self.extractor.preprocess_audio_cpu(wav_np)
        if self.device.type == "cuda":
            f_in = f_in.pin_memory()
            fm_in = fm_in.pin_memory()
        return f_in, fm_in, n_audio, n_audio_pad

    @torch.inference_mode()
    def infer_same_bucket_batch(
        self,
        batch_items: list[Tuple[torch.Tensor, torch.Tensor, int, int]],
    ) -> list[dict]:
        """
        Stage 2 CUDA inference for a batch sharing the exact same `n_audio_pad` bucket.
        Returns a list of compact CPU numpy dicts (ready for multiprocessing Queue 2):
          {
            "argmax_ids": int32[T],
            "topk_ids": int32[T, K],
            "topk_lprobs": float32[T, K],
            "blank_lprobs": float32[T],
            "num_frames": int(T),
          }
        """
        if not batch_items:
            return []

        is_cuda = self.device.type == "cuda"
        # Move pinned tensors with non_blocking=True via batched Audio Tower + LM
        if is_cuda:
            ctx = torch.amp.autocast("cuda", dtype=self.amp_dtype)
        else:
            from contextlib import nullcontext
            ctx = nullcontext()

        with ctx:
            feats_list = self._extract_batch_cuda_non_blocking(batch_items)

            reader_dtype = self.reader.reader.input_proj.weight.dtype
            # Group by exact feature length `n_audio` so Conformer Reader runs batched
            # without any zero-padding distortion.
            logits_list: list[Optional[torch.Tensor]] = [None] * len(feats_list)
            len_groups: dict[int, list[int]] = {}
            for idx, feat in enumerate(feats_list):
                len_groups.setdefault(int(feat.size(0)), []).append(idx)

            for _, idxs in len_groups.items():
                if len(idxs) == 1:
                    i0 = idxs[0]
                    f0 = feats_list[i0].unsqueeze(0).to(
                        device=self.device, dtype=reader_dtype, non_blocking=is_cuda
                    )
                    logits_list[i0] = self.reader(f0).squeeze(0)
                else:
                    stacked = torch.stack([feats_list[i] for i in idxs], dim=0).to(
                        device=self.device, dtype=reader_dtype, non_blocking=is_cuda
                    )
                    batched_logits = self.reader(stacked)
                    for pos, orig_idx in enumerate(idxs):
                        logits_list[orig_idx] = batched_logits[pos]

            # Immediately compute log_softmax + Top-K on GPU, transfer compact arrays to CPU
            results: list[dict] = []
            for logits in logits_list:
                assert logits is not None
                lprobs = torch.nn.functional.log_softmax(logits.float(), dim=-1)
                k = min(32, int(lprobs.size(-1)))
                topk_lprobs, topk_ids = torch.topk(lprobs, k=k, dim=-1)
                argmax_ids = topk_ids[:, 0]
                blank_lprobs = lprobs[:, 0]

                results.append(
                    {
                        "argmax_ids": argmax_ids.detach().cpu().to(torch.int32).numpy(),
                        "topk_ids": topk_ids.detach().cpu().to(torch.int32).numpy(),
                        "topk_lprobs": topk_lprobs.detach().cpu().float().numpy(),
                        "blank_lprobs": blank_lprobs.detach().cpu().float().numpy(),
                        "num_frames": int(lprobs.size(0)),
                    }
                )

        return results

    def _extract_batch_cuda_non_blocking(
        self,
        batch_items: list[Tuple[torch.Tensor, torch.Tensor, int, int]],
    ) -> list[torch.Tensor]:
        """
        CUDA-optimized version of `extractor.extract_batch_same_bucket` using
        `non_blocking=True` H2D transfers and keeping MRL features on GPU for Conformer.
        """
        B = len(batch_items)
        if B == 1:
            f_in, fm_in, n_audio, n_audio_pad = batch_items[0]
            feat = self.extractor.extract_from_preprocessed(f_in, fm_in, n_audio, n_audio_pad)
            return [feat]

        ext = self.extractor
        is_cuda = self.device.type == "cuda"
        n_audio_pad = batch_items[0][3]
        n_list = [it[2] for it in batch_items]
        tok_target = n_audio_pad + 4

        f_dev = torch.cat([it[0] for it in batch_items], dim=0).to(
            self.device, dtype=torch.bfloat16, non_blocking=is_cuda
        )
        fm_dev = torch.cat([it[1] for it in batch_items], dim=0).to(
            self.device, non_blocking=is_cuda
        )
        n_t = torch.tensor(n_list, device=self.device)

        at = ext.model.audio_tower
        lm = ext.model.language_model

        hidden_states, _ = at.subsample_conv_projection(f_dev, fm_dev)
        audio_attn_mask = ext._get_batched_audio_mask(n_t, n_audio_pad)

        for encoder_layer in at.layers:
            hidden_states = encoder_layer(
                hidden_states,
                attention_mask=audio_attn_mask,
                position_embeddings=ext._pos_emb_const,
            )
        audio_proj = ext.model.embed_audio(inputs_embeds=at.output_proj(hidden_states))

        t = torch.arange(tok_target, device=self.device).view(1, tok_target, 1)
        n3 = n_t.view(B, 1, 1)
        inputs_embeds = ext._pad_emb.expand(B, tok_target, -1)
        shifted = torch.nn.functional.pad(audio_proj, (0, 0, 2, 2))
        inputs_embeds = torch.where((t >= 2) & (t < 2 + n3), shifted, inputs_embeds)
        inputs_embeds = torch.where(t == 0, ext._prefix_emb[:, 0:1], inputs_embeds)
        inputs_embeds = torch.where(t == 1, ext._prefix_emb[:, 1:2], inputs_embeds)
        inputs_embeds = torch.where(t == 2 + n3, ext._suffix_emb[:, 0:1], inputs_embeds)
        inputs_embeds = torch.where(t == 3 + n3, ext._suffix_emb[:, 1:2], inputs_embeds)

        am_dev = (torch.arange(tok_target, device=self.device).unsqueeze(0) < (n_t + 4).unsqueeze(1)).long()
        mk = {"config": lm.config, "inputs_embeds": inputs_embeds, "attention_mask": am_dev}
        am_map = {
            "full_attention": ext._eg2_create_mask(**mk),
            "sliding_attention": ext._eg2_create_sliding_mask(**mk),
        }

        pos_emb = ext._rope_cache.get(tok_target)
        if pos_emb is None:
            pos_ids = torch.arange(tok_target, device=self.device).unsqueeze(0)
            pos_emb = {lt: lm.rotary_emb(inputs_embeds[0:1], pos_ids, lt) for lt in lm.unique_layer_types}
            ext._rope_cache[tok_target] = pos_emb

        per_layer_inputs = lm.ple(inputs_embeds)
        h = inputs_embeds
        for i, encoder_layer in enumerate(lm.layers):
            lt = lm.config.layer_types[i]
            h = encoder_layer(
                h,
                per_layer_inputs[:, :, i, :],
                attention_mask=am_map[lt],
                position_embeddings=pos_emb[lt],
            )

        # Keep MRL 256d features directly on GPU (no redundant D2H -> H2D roundtrip!)
        mrl_256 = torch.nn.functional.linear(lm.norm(h)[:, 2 : 2 + n_audio_pad, :], ext._proj_w_256)
        return [
            torch.nn.functional.normalize(mrl_256[i, :n].float(), p=2, dim=-1).to(torch.bfloat16)
            for i, n in enumerate(n_list)
        ]

    def unload(self) -> None:
        """Free GPU memory explicitly if needed."""
        self.reader = None
        self.extractor = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
