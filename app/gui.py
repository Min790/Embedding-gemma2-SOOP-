"""
Clean, minimal Tkinter GUI for Embedding gemma2 time line.
- Accepts a video URL (SOOP / Chzzk / Cime / YouTube / etc.) OR local video/audio file.
- Supports direct analysis, manual link-only download, and manual export (.txt / .srt / .json).
- Provides checkboxes for auto-deleting downloaded temp media and checkpoint resume.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk
from typing import List, Optional

from .config import DOWNLOADS_DIR, OUTPUTS_DIR, SUPPORTED_MEDIA_EXTS, setup_portable_env
from .downloader import (
    DownloadCancelled,
    MediaDownloader,
    find_sibling_parts,
    sort_part_paths,
)
from .exporter import render_timeline_json, render_timeline_srt, render_timeline_txt
from .pipeline import PipelineResult, TimelinePipeline
from .vram_manager import get_gpu_info

C = {
    "bg": "#F6F8FC",
    "card": "#FFFFFF",
    "border": "#E2E8F0",
    "primary": "#3B6BF5",
    "primary_dk": "#2952D9",
    "secondary": "#EEF2FF",
    "secondary_fg": "#2952D9",
    "danger": "#EF4444",
    "danger_dk": "#DC2626",
    "success": "#10B981",
    "text": "#1E293B",
    "sub": "#64748B",
    "hint": "#94A3B8",
    "log_bg": "#F8FAFC",
}


class TimelineApp:
    def __init__(self, root: tk.Tk):
        setup_portable_env()
        self.root = root
        self.root.title("EmbeddingGemma-2 타임라인 분석기 (Notesoop-STT-Ko-v2)")
        self.root.geometry("880x780")
        self.root.minsize(780, 680)
        self.root.configure(bg=C["bg"])

        self.pipeline = TimelinePipeline()
        self.is_running = False
        self.cancel_event = threading.Event()
        self.last_result: Optional[PipelineResult] = None
        self.current_sentences: List[dict] = []

        self.input_var = tk.StringVar()
        self.delete_dl_var = tk.BooleanVar(value=True)
        self.resume_var = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(value="대기 중 — 영상 링크를 입력하거나 로컬 파일을 선택하세요.")
        self.pct_var = tk.StringVar(value="0%")

        self._setup_styles()
        self._build_ui()
        self._refresh_hw_badge()

    def _setup_styles(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(
            "Blue.Horizontal.TProgressbar",
            troughcolor="#E2E8F0",
            background=C["primary"],
            bordercolor="#E2E8F0",
            lightcolor=C["primary"],
            darkcolor=C["primary"],
            thickness=10,
        )

    def _build_ui(self) -> None:
        pad_x = 18

        # ── Header ──────────────────────────────────────────────
        header = tk.Frame(self.root, bg=C["bg"])
        header.pack(fill=tk.X, padx=pad_x, pady=(14, 8))

        tk.Label(
            header,
            text="EmbeddingGemma-2 타임라인 분석기",
            font=("Malgun Gothic", 15, "bold"),
            bg=C["bg"],
            fg=C["text"],
        ).pack(side=tk.LEFT)

        self.hw_badge = tk.Label(
            header,
            text="하드웨어 감지 중...",
            font=("Malgun Gothic", 9, "bold"),
            bg=C["secondary"],
            fg=C["secondary_fg"],
            padx=10,
            pady=4,
        )
        self.hw_badge.pack(side=tk.RIGHT)

        # ── Input Card ──────────────────────────────────────────
        in_card = tk.Frame(
            self.root,
            bg=C["card"],
            highlightbackground=C["border"],
            highlightthickness=1,
            padx=14,
            pady=12,
        )
        in_card.pack(fill=tk.X, padx=pad_x, pady=(0, 10))

        tk.Label(
            in_card,
            text="영상 링크 (SOOP · 치지직 · 씨미 · YouTube 등) 또는 로컬 영상/오디오 경로",
            font=("Malgun Gothic", 10, "bold"),
            bg=C["card"],
            fg=C["text"],
        ).pack(anchor=tk.W, pady=(0, 6))

        row1 = tk.Frame(in_card, bg=C["card"])
        row1.pack(fill=tk.X)

        self.input_entry = tk.Entry(
            row1,
            textvariable=self.input_var,
            font=("Malgun Gothic", 10),
            bg="#FFFFFF",
            fg=C["text"],
            relief=tk.SOLID,
            bd=1,
        )
        self.input_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=6, padx=(0, 8))

        self.browse_btn = tk.Button(
            row1,
            text="📂 로컬 파일 선택",
            command=self._browse_file,
            font=("Malgun Gothic", 9, "bold"),
            bg=C["secondary"],
            fg=C["secondary_fg"],
            activebackground="#DCE4FF",
            relief=tk.FLAT,
            padx=12,
            pady=6,
            cursor="hand2",
        )
        self.browse_btn.pack(side=tk.LEFT, padx=(0, 6))

        self.manual_dl_btn = tk.Button(
            row1,
            text="⬇ 링크만 다운로드",
            command=self._start_manual_download,
            font=("Malgun Gothic", 9, "bold"),
            bg="#F1F5F9",
            fg=C["text"],
            activebackground="#E2E8F0",
            relief=tk.FLAT,
            padx=12,
            pady=6,
            cursor="hand2",
        )
        self.manual_dl_btn.pack(side=tk.LEFT)

        # Options row
        opt_row = tk.Frame(in_card, bg=C["card"])
        opt_row.pack(fill=tk.X, pady=(10, 0))

        tk.Checkbutton(
            opt_row,
            text="링크 다운로드 파일 분석 후 자동 삭제",
            variable=self.delete_dl_var,
            font=("Malgun Gothic", 9),
            bg=C["card"],
            fg=C["text"],
            activebackground=C["card"],
            cursor="hand2",
        ).pack(side=tk.LEFT, padx=(0, 16))

        tk.Checkbutton(
            opt_row,
            text="기존 1시간 체크포인트 이어서 분석 (Resume)",
            variable=self.resume_var,
            font=("Malgun Gothic", 9),
            bg=C["card"],
            fg=C["text"],
            activebackground=C["card"],
            cursor="hand2",
        ).pack(side=tk.LEFT)

        tk.Label(
            opt_row,
            text="※ 오디오 우선 / SOOP 분할 VOD 자동 병합",
            font=("Malgun Gothic", 8),
            bg=C["card"],
            fg=C["sub"],
        ).pack(side=tk.RIGHT)

        # ── Action & Progress Card ──────────────────────────────
        act_row = tk.Frame(self.root, bg=C["bg"])
        act_row.pack(fill=tk.X, padx=pad_x, pady=(0, 8))

        self.start_btn = tk.Button(
            act_row,
            text="▶  타임라인 분석 시작",
            command=self._start_analysis,
            font=("Malgun Gothic", 11, "bold"),
            bg=C["primary"],
            fg="#FFFFFF",
            activebackground=C["primary_dk"],
            activeforeground="#FFFFFF",
            relief=tk.FLAT,
            height=2,
            cursor="hand2",
        )
        self.start_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))

        self.cancel_btn = tk.Button(
            act_row,
            text="⏹ 중단",
            command=self._request_cancel,
            font=("Malgun Gothic", 10, "bold"),
            bg=C["border"],
            fg=C["sub"],
            activebackground=C["danger_dk"],
            activeforeground="#FFFFFF",
            relief=tk.FLAT,
            width=11,
            height=2,
            state=tk.DISABLED,
        )
        self.cancel_btn.pack(side=tk.LEFT)

        prog_card = tk.Frame(
            self.root,
            bg=C["card"],
            highlightbackground=C["border"],
            highlightthickness=1,
            padx=14,
            pady=10,
        )
        prog_card.pack(fill=tk.X, padx=pad_x, pady=(0, 10))

        st_row = tk.Frame(prog_card, bg=C["card"])
        st_row.pack(fill=tk.X, pady=(0, 6))

        tk.Label(
            st_row,
            textvariable=self.status_var,
            font=("Malgun Gothic", 9, "bold"),
            bg=C["card"],
            fg=C["text"],
            anchor=tk.W,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        tk.Label(
            st_row,
            textvariable=self.pct_var,
            font=("Malgun Gothic", 9, "bold"),
            bg=C["card"],
            fg=C["primary"],
        ).pack(side=tk.RIGHT)

        self.progress_bar = ttk.Progressbar(
            prog_card,
            style="Blue.Horizontal.TProgressbar",
            orient=tk.HORIZONTAL,
            mode="determinate",
            maximum=100,
        )
        self.progress_bar.pack(fill=tk.X)

        # ── Timeline Preview & Manual Export Card ───────────────
        res_card = tk.Frame(
            self.root,
            bg=C["card"],
            highlightbackground=C["border"],
            highlightthickness=1,
            padx=14,
            pady=10,
        )
        res_card.pack(fill=tk.BOTH, expand=True, padx=pad_x, pady=(0, 10))

        res_hdr = tk.Frame(res_card, bg=C["card"])
        res_hdr.pack(fill=tk.X, pady=(0, 6))

        tk.Label(
            res_hdr,
            text="타임라인 결과 미리보기",
            font=("Malgun Gothic", 10, "bold"),
            bg=C["card"],
            fg=C["text"],
        ).pack(side=tk.LEFT)

        btn_specs = [
            ("📁 출력 폴더", self._open_output_dir),
            ("📋 전체 복사", self._copy_timeline),
            ("💾 JSON 저장", lambda: self._manual_save("json")),
            ("💾 SRT 저장", lambda: self._manual_save("srt")),
            ("💾 TXT 저장", lambda: self._manual_save("txt")),
        ]
        for label, cmd in btn_specs:
            tk.Button(
                res_hdr,
                text=label,
                command=cmd,
                font=("Malgun Gothic", 8, "bold"),
                bg=C["secondary"],
                fg=C["secondary_fg"],
                activebackground="#DCE4FF",
                relief=tk.FLAT,
                padx=9,
                pady=3,
                cursor="hand2",
            ).pack(side=tk.RIGHT, padx=(5, 0))

        self.timeline_text = scrolledtext.ScrolledText(
            res_card,
            font=("Consolas", 9),
            bg="#FFFFFF",
            fg=C["text"],
            relief=tk.SOLID,
            bd=1,
            wrap=tk.WORD,
            height=13,
        )
        self.timeline_text.pack(fill=tk.BOTH, expand=True)

        # ── Log Card ────────────────────────────────────────────
        log_card = tk.Frame(
            self.root,
            bg=C["card"],
            highlightbackground=C["border"],
            highlightthickness=1,
            padx=14,
            pady=8,
        )
        log_card.pack(fill=tk.X, padx=pad_x, pady=(0, 14))

        tk.Label(
            log_card,
            text="실행 로그",
            font=("Malgun Gothic", 9, "bold"),
            bg=C["card"],
            fg=C["sub"],
        ).pack(anchor=tk.W, pady=(0, 4))

        self.log_text = scrolledtext.ScrolledText(
            log_card,
            font=("Malgun Gothic", 8),
            bg=C["log_bg"],
            fg=C["text"],
            relief=tk.SOLID,
            bd=1,
            height=7,
            state=tk.DISABLED,
        )
        self.log_text.pack(fill=tk.X)

    # ── Helpers ──────────────────────────────────────────────────
    def _refresh_hw_badge(self) -> None:
        info = get_gpu_info(model_loaded=False)
        if info["available"]:
            precision = "BF16" if info["bf16_supported"] else "FP16"
            txt = (
                f"GPU: {info['name']} ({info['free_gb']:.1f}/{info['total_gb']:.1f} GB) · "
                f"{precision} · 예상 배치 {info['optimal_batch']}"
            )
            self.hw_badge.config(text=txt, bg="#ECFDF5", fg="#047857")
        else:
            self.hw_badge.config(text="CPU 모드 (NVIDIA CUDA 미감지)", bg="#FEF3C7", fg="#B45309")

    def safe_log(self, msg: str) -> None:
        def _append():
            self.log_text.config(state=tk.NORMAL)
            self.log_text.insert(tk.END, msg + "\n")
            self.log_text.see(tk.END)
            self.log_text.config(state=tk.DISABLED)

        self.root.after(0, _append)

    def safe_status(self, pct: float, msg: str) -> None:
        def _upd():
            p = max(0.0, min(100.0, float(pct)))
            self.progress_bar["value"] = p
            self.pct_var.set(f"{p:.0f}%")
            self.status_var.set(msg)

        self.root.after(0, _upd)

    def safe_update_timeline(self, sentences: List[dict]) -> None:
        self.current_sentences = list(sentences)
        txt = render_timeline_txt(sentences)

        def _upd():
            self.timeline_text.delete("1.0", tk.END)
            self.timeline_text.insert(tk.END, txt)
            self.timeline_text.see(tk.END)

        self.root.after(0, _upd)

    def _set_busy(self, busy: bool) -> None:
        self.is_running = busy

        def _apply():
            if busy:
                self.start_btn.config(state=tk.DISABLED, bg=C["border"], fg=C["sub"])
                self.browse_btn.config(state=tk.DISABLED)
                self.manual_dl_btn.config(state=tk.DISABLED)
                self.cancel_btn.config(state=tk.NORMAL, bg=C["danger"], fg="#FFFFFF", cursor="hand2")
            else:
                self.start_btn.config(state=tk.NORMAL, bg=C["primary"], fg="#FFFFFF")
                self.browse_btn.config(state=tk.NORMAL)
                self.manual_dl_btn.config(state=tk.NORMAL)
                self.cancel_btn.config(state=tk.DISABLED, bg=C["border"], fg=C["sub"], cursor="arrow")
                self._refresh_hw_badge()

        self.root.after(0, _apply)

    def _is_url(self, text: str) -> bool:
        low = text.strip().lower()
        return low.startswith("http://") or low.startswith("https://")

    # ── Actions ──────────────────────────────────────────────────
    def _browse_file(self) -> None:
        patterns = " ".join(f"*{ext}" for ext in SUPPORTED_MEDIA_EXTS)
        paths = filedialog.askopenfilenames(
            title="분석할 영상 또는 오디오 파일 선택 (분할 파트 다중 선택 가능)",
            filetypes=[("영상/오디오 파일", patterns), ("모든 파일", "*.*")],
        )
        if not paths:
            return

        selected = list(paths)
        if len(selected) == 1:
            siblings = find_sibling_parts(selected[0])
            if len(siblings) > 1:
                use_all = messagebox.askyesno(
                    "분할 파트 감지",
                    f"같은 폴더에 분할 파트 파일 {len(siblings)}개가 감지되었습니다.\n\n"
                    f"• 첫 파트: {Path(siblings[0]).name}\n"
                    f"• 마지막 파트: {Path(siblings[-1]).name}\n\n"
                    "모든 파트를 순서대로 자동 병합해서 하나의 타임라인으로 분석할까요?",
                )
                if use_all:
                    selected = siblings

        if len(selected) > 1:
            selected = sort_part_paths(selected)
            self.input_var.set(" | ".join(selected))
            self.safe_log(f"📂 로컬 분할 파일 {len(selected)}개 지정됨 (자동 병합 분석):")
            for idx, p in enumerate(selected, 1):
                self.safe_log(f"   [{idx}] {Path(p).name}")
        else:
            self.input_var.set(selected[0])
            self.safe_log(f"📂 로컬 파일 지정됨: {selected[0]}")

    def _request_cancel(self) -> None:
        if self.is_running:
            self.cancel_event.set()
            self.safe_log("🛑 중단 요청됨... 현재 단계를 안전하게 정리하는 중입니다.")
            self.safe_status(self.progress_bar["value"], "중단 처리 중...")

    def _start_manual_download(self) -> None:
        if self.is_running:
            return
        target = self.input_var.get().strip()
        if not self._is_url(target):
            messagebox.showwarning("안내", "수동 다운로드는 http:// 또는 https:// 영상 링크를 입력한 뒤 눌러주세요.")
            return

        self.cancel_event.clear()
        self._set_busy(True)
        self.safe_status(0, "수동 최저화질/오디오 다운로드 시작...")
        threading.Thread(target=self._worker_manual_download, args=(target,), daemon=True).start()

    def _worker_manual_download(self, url: str) -> None:
        try:
            dl = MediaDownloader(
                save_dir=DOWNLOADS_DIR,
                thread_count=8,
                log_cb=self.safe_log,
                progress_cb=self.safe_status,
                cancel_event=self.cancel_event,
            )
            local_path, clean_title = dl.download_lowest_for_analysis(url)
            self.root.after(0, lambda: self.input_var.set(local_path))
            self.safe_status(100, f"✅ 수동 다운로드 완료: {Path(local_path).name}")
            self.root.after(
                0,
                lambda: messagebox.showinfo(
                    "다운로드 완료",
                    f"파일이 다운로드되었습니다.\n\n{local_path}\n\n입력칸에 로컬 경로가 자동 설정되었습니다. 바로 '타임라인 분석 시작'을 누르실 수 있습니다.",
                ),
            )
        except DownloadCancelled:
            self.safe_log("🛑 수동 다운로드가 중단되었습니다.")
            self.safe_status(0, "🛑 중단됨")
        except Exception as e:
            self.safe_log(f"❌ 수동 다운로드 오류: {e}")
            self.safe_status(0, "❌ 다운로드 실패")
            self.root.after(0, lambda err=str(e): messagebox.showerror("다운로드 오류", err))
        finally:
            self._set_busy(False)

    def _start_analysis(self) -> None:
        if self.is_running:
            return
        target = self.input_var.get().strip()
        if not target:
            messagebox.showwarning("입력 필요", "영상 링크를 입력하거나 로컬 파일을 선택해주세요.")
            return

        is_url = self._is_url(target)
        if not is_url:
            parts = [p.strip() for p in target.split("|") if p.strip()]
            missing = [p for p in parts if not os.path.exists(p)]
            if missing:
                messagebox.showerror("파일 없음", f"파일을 찾을 수 없습니다:\n{missing[0]}")
                return

        self.cancel_event.clear()
        self.current_sentences = []
        self.timeline_text.delete("1.0", tk.END)
        self._set_busy(True)
        self.safe_status(1, "작업 시작 중...")

        threading.Thread(
            target=self._worker_analysis,
            args=(target, is_url, self.delete_dl_var.get(), self.resume_var.get()),
            daemon=True,
        ).start()

    def _worker_analysis(
        self,
        target: str,
        is_url: bool,
        delete_downloaded: bool,
        resume_checkpoints: bool,
    ) -> None:
        try:
            res = self.pipeline.run(
                url_or_path=target,
                is_url=is_url,
                output_root=OUTPUTS_DIR,
                delete_downloaded=delete_downloaded,
                resume_checkpoints=resume_checkpoints,
                cancel_event=self.cancel_event,
                log_cb=self.safe_log,
                status_cb=self.safe_status,
                on_sentences_cb=self.safe_update_timeline,
            )
            self.last_result = res
            self.safe_update_timeline(res.sentences)
            self.root.after(
                0,
                lambda: messagebox.showinfo(
                    "분석 완료",
                    f"타임라인 생성이 완료되었습니다!\n\n"
                    f"• 총 문장 수: {len(res.sentences)}개\n"
                    f"• 소요 시간: {res.elapsed_sec:.1f}초\n"
                    f"• 저장 폴더: {res.output_dir}",
                ),
            )
        except DownloadCancelled:
            self.safe_log("🛑 사용자 요청으로 작업이 중단되었습니다.")
            self.safe_status(0, "🛑 중단됨")
        except Exception as e:
            self.safe_log(f"❌ 오류 발생: {e}")
            self.safe_status(0, "❌ 오류 발생")
            self.root.after(0, lambda err=str(e): messagebox.showerror("오류", err))
        finally:
            self._set_busy(False)

    def _copy_timeline(self) -> None:
        txt = self.timeline_text.get("1.0", tk.END).strip()
        if not txt:
            messagebox.showinfo("안내", "복사할 타임라인 결과가 없습니다.")
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(txt)
        self.safe_log("📋 타임라인을 클립보드에 복사했습니다.")

    def _manual_save(self, fmt: str) -> None:
        if not self.current_sentences:
            messagebox.showinfo("안내", "저장할 타임라인 결과가 없습니다. 먼저 분석을 실행해주세요.")
            return

        default_title = self.last_result.title if self.last_result else "timeline"
        ext_map = {
            "txt": (".txt", [("텍스트 타임라인 (*.txt)", "*.txt")]),
            "srt": (".srt", [("자막 파일 (*.srt)", "*.srt")]),
            "json": (".json", [("JSON 데이터 (*.json)", "*.json")]),
        }
        ext, ftypes = ext_map[fmt]
        save_path = filedialog.asksaveasfilename(
            title=f"타임라인 {fmt.upper()} 저장",
            initialfile=f"{default_title}_timeline{ext}",
            defaultextension=ext,
            filetypes=ftypes,
        )
        if not save_path:
            return

        if fmt == "txt":
            content = render_timeline_txt(self.current_sentences)
        elif fmt == "srt":
            content = render_timeline_srt(self.current_sentences)
        else:
            meta = {"title": default_title}
            content = render_timeline_json(self.current_sentences, metadata=meta)

        Path(save_path).write_text(content, encoding="utf-8")
        self.safe_log(f"💾 수동 저장 완료: {save_path}")

    def _open_output_dir(self) -> None:
        target_dir = self.last_result.output_dir if self.last_result else OUTPUTS_DIR
        target_dir.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(target_dir))


def launch_gui() -> None:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    root = tk.Tk()
    TimelineApp(root)
    root.mainloop()
