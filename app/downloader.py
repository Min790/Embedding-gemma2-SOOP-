"""
Media downloader supporting SOOP, Chzzk, Cime, and general yt-dlp URLs.
Always prefers audio-only streams (`worstaudio`) when available, otherwise
downloads the lowest-resolution video stream (`worst`) directly into `downloads/`.
Never uses AppData/Local/Temp.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, List, Optional, Tuple
from urllib.parse import urljoin, urlparse

import requests
import yt_dlp

from .config import (
    DOWNLOADS_DIR,
    get_ffmpeg_path,
    get_subprocess_startupinfo,
    probe_media_duration,
    sanitize_name,
)

LogCB = Optional[Callable[[str], None]]
ProgressCB = Optional[Callable[[float, str], None]]

_PART_PATTERN = re.compile(r"^(.*?)\s*\(part\s*(\d+)\)", re.IGNORECASE)


def strip_part_suffix(title: str) -> str:
    """Remove trailing `(part 1)` / `[id]` noise from a SOOP part title."""
    cleaned = re.sub(r"\s*\(part\s*\d+\)\s*(?:\[[^\]]+\])?\s*$", "", title, flags=re.IGNORECASE).strip()
    return cleaned or title


def _natural_part_key(path_str: str):
    name = Path(path_str).stem
    m = _PART_PATTERN.match(name)
    if m:
        return (0, m.group(1).strip().lower(), int(m.group(2)), name.lower())
    # Generic natural sort for numbers
    parts = [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", name)]
    return (1, "", 0, parts)


def sort_part_paths(paths: List[str]) -> List[str]:
    """Sort local part paths in natural ascending part order."""
    return sorted(paths, key=_natural_part_key)


def find_sibling_parts(file_path: str) -> List[str]:
    """
    If `file_path` looks like `<prefix> (part N) ...`, find all sibling parts
    with the same `<prefix>` and extension in the same directory, sorted by part number.
    """
    p = Path(file_path)
    if not p.exists():
        return [file_path]
    m = _PART_PATTERN.match(p.stem)
    if not m:
        return [str(p)]

    prefix = m.group(1).strip()
    ext = p.suffix.lower()
    siblings: List[Tuple[int, str]] = []
    for cand in p.parent.iterdir():
        if not cand.is_file() or cand.suffix.lower() != ext:
            continue
        cm = _PART_PATTERN.match(cand.stem)
        if cm and cm.group(1).strip() == prefix:
            siblings.append((int(cm.group(2)), str(cand.resolve())))

    if len(siblings) <= 1:
        return [str(p.resolve())]
    siblings.sort(key=lambda x: x[0])
    return [s[1] for s in siblings]


def merge_media_parts_audio(
    part_paths: List[str],
    out_dir: Optional[Path] = None,
    base_title: Optional[str] = None,
    delete_parts: bool = False,
    log_cb: LogCB = None,
    progress_cb: ProgressCB = None,
    cancel_event: Optional[threading.Event] = None,
) -> Tuple[str, str]:
    """
    Concatenate multi-part media files (e.g., SOOP part 1..N) into a single continuous
    audio file (.m4a) using FFmpeg concat demuxer with lossless audio stream copy (`-vn -c:a copy`).
    Falls back to AAC re-encode if part audio codecs differ.
    Never uses AppData/Local/Temp (list file is stored inside `out_dir`).
    Returns (merged_file_path, clean_base_title).
    """
    if not part_paths:
        raise ValueError("병합할 파일 목록이 비어 있습니다.")
    if len(part_paths) == 1:
        p = Path(part_paths[0])
        return str(p.resolve()), sanitize_name(base_title or strip_part_suffix(p.stem))

    def _log(msg: str) -> None:
        if log_cb:
            log_cb(msg)

    def _prog(pct: float, msg: str) -> None:
        if progress_cb:
            progress_cb(pct, msg)

    ffmpeg_bin = get_ffmpeg_path()
    target_dir = Path(out_dir or DOWNLOADS_DIR)
    target_dir.mkdir(parents=True, exist_ok=True)

    raw_title = base_title or strip_part_suffix(Path(part_paths[0]).stem)
    clean_title = sanitize_name(raw_title)
    out_path = target_dir / f"{clean_title}_merged.m4a"
    list_path = target_dir / f"_concat_list_{os.getpid()}_{int(time.time())}.txt"

    # Estimate total duration for progress display
    total_dur = 0.0
    for pp in part_paths:
        total_dur += probe_media_duration(pp, ffmpeg_path=ffmpeg_bin)

    _log(
        f"🧩 분할 파트 {len(part_paths)}개 병합 시작 (오디오 스트림 무손실 복사, 예상 총 길이 {total_dur/60:.1f}분)..."
    )

    def _run_ffmpeg_concat(reencode: bool) -> int:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-f", "concat",
            "-safe", "0",
            "-i", str(list_path),
            "-vn",
        ]
        if reencode:
            cmd.extend(["-c:a", "aac", "-b:a", "96k"])
        else:
            cmd.extend(["-c:a", "copy"])
        cmd.extend(["-movflags", "+faststart", str(out_path)])

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            startupinfo=get_subprocess_startupinfo(),
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        time_re = re.compile(r"time=(\d{2}):(\d{2}):(\d{2}\.\d+)")
        assert proc.stdout is not None
        last_ts = 0.0
        for line in proc.stdout:
            if cancel_event and cancel_event.is_set():
                try:
                    proc.kill()
                except Exception:
                    pass
                raise DownloadCancelled("병합이 취소되었습니다.")
            tm = time_re.search(line)
            if tm and total_dur > 0:
                now = time.time()
                if now - last_ts >= 0.25:
                    last_ts = now
                    cur = int(tm.group(1)) * 3600 + int(tm.group(2)) * 60 + float(tm.group(3))
                    pct = min(99.0, (cur / total_dur) * 100.0)
                    _prog(pct, f"분할 파트 {len(part_paths)}개 병합 중... ({pct:.0f}%)")
        return proc.wait()

    try:
        # Write FFmpeg concat demuxer manifest inside target_dir
        lines = []
        for pp in part_paths:
            norm = os.path.abspath(pp).replace("\\", "/")
            escaped = norm.replace("'", "'\\''")
            lines.append(f"file '{escaped}'")
        list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        rc = _run_ffmpeg_concat(reencode=False)
        if rc != 0 or not out_path.exists() or out_path.stat().st_size < 1000:
            _log("⚠️ 스트림 복사 병합 실패 → AAC 호환 인코딩으로 재시도 중...")
            rc = _run_ffmpeg_concat(reencode=True)

        if rc != 0 or not out_path.exists() or out_path.stat().st_size < 1000:
            raise RuntimeError("FFmpeg 분할 파트 병합에 실패했습니다.")

        merged_mb = out_path.stat().st_size / (1024 * 1024)
        merged_dur = probe_media_duration(str(out_path), ffmpeg_path=ffmpeg_bin)
        _prog(100.0, "분할 파트 병합 완료")
        _log(
            f"✅ 병합 완료: {out_path.name} ({merged_mb:.1f} MB · 총 {merged_dur/60:.1f}분)"
        )

        if delete_parts:
            for pp in part_paths:
                try:
                    if os.path.abspath(pp) != str(out_path.resolve()) and os.path.exists(pp):
                        os.remove(pp)
                except Exception:
                    pass
            _log(f"🧹 원본 분할 파트 {len(part_paths)}개 정리 완료")

        return str(out_path.resolve()), clean_title
    except Exception:
        if out_path.exists():
            try:
                out_path.unlink()
            except Exception:
                pass
        raise
    finally:
        if list_path.exists():
            try:
                list_path.unlink()
            except Exception:
                pass


class DownloadCancelled(Exception):
    """Raised when the user cancels an active download."""


class _YtdlpLogger:
    def __init__(self, log_cb: LogCB):
        self._log = log_cb

    def debug(self, msg: str) -> None:
        if not self._log:
            return
        if msg.startswith("[download]") and "Destination" not in msg:
            return
        if "frag" in msg.lower() or "part" in msg.lower():
            return
        self._log(msg)

    def info(self, msg: str) -> None:
        if self._log:
            self._log(msg)

    def warning(self, msg: str) -> None:
        if self._log:
            self._log(f"⚠️ {msg}")

    def error(self, msg: str) -> None:
        if "취소되었습니다" in msg:
            return
        if self._log:
            self._log(f"❌ {msg}")


class MediaDownloader:
    """
    SDChan-compatible lowest-quality / audio-first downloader.
    Supported platforms:
      - SOOP (vod.sooplive.co.kr / vod.sooplive.com / catch / clip)
      - Chzzk (chzzk.naver.com/video/ and /clips/, including Live Rewind)
      - Cime (ci.me/vods/ and /clips/)
      - Any yt-dlp supported URL (YouTube, Twitch, etc.)
    """

    def __init__(
        self,
        save_dir: Optional[Path] = None,
        thread_count: int = 8,
        log_cb: LogCB = None,
        progress_cb: ProgressCB = None,
        cancel_event: Optional[threading.Event] = None,
    ):
        self.save_dir = Path(save_dir or DOWNLOADS_DIR)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.thread_count = max(1, int(thread_count))
        self.log_cb = log_cb
        self.progress_cb = progress_cb
        self.cancel_event = cancel_event or threading.Event()
        self._last_ui_ts = 0.0

    def _log(self, msg: str) -> None:
        if self.log_cb:
            self.log_cb(msg)

    def _progress(self, pct: float, msg: str) -> None:
        if self.progress_cb:
            self.progress_cb(pct, msg)

    def _check_cancel(self) -> None:
        if self.cancel_event.is_set():
            raise DownloadCancelled("다운로드가 취소되었습니다.")

    def download_lowest_for_analysis(self, url: str) -> Tuple[str, str]:
        """
        Download media at lowest quality (preferring audio-only if available).
        Returns (local_file_path, clean_title).
        """
        url = url.strip()
        if not url:
            raise ValueError("URL이 비어 있습니다.")

        # 1. SOOP URL normalization (matches SDChan New_UI.py)
        if "sooplive.co.kr/player/" in url or "vod.sooplive.com/player/" in url:
            for suffix in ("/catch", "/clip"):
                if url.endswith(suffix):
                    url = url[: -len(suffix)]
                    self._log(f"ℹ️ SOOP 캐치/클립 주소 감지 → suffix 제거: {url}")
                    break
            if "vod.sooplive.com/player/" in url:
                url = url.replace("vod.sooplive.com/player/", "vod.sooplive.co.kr/player/")
                self._log(f"ℹ️ SOOP 신 도메인 → yt-dlp 호환 주소 변환: {url}")

        # 2. Cime
        if "ci.me/" in url:
            return self._download_cime(url)

        # 3. Chzzk
        if "chzzk.naver.com/clips/" in url or "chzzk.naver.com/video/" in url:
            return self._download_chzzk(url)

        # 4. SOOP & General yt-dlp (YouTube, Twitch, etc.)
        return self._download_ytdlp_lowest(url)

    # ------------------------------------------------------------------
    # yt-dlp (SOOP, YouTube, generic) — Audio-only first, else worst video
    # ------------------------------------------------------------------
    def _download_ytdlp_lowest(self, url: str, forced_title: Optional[str] = None) -> Tuple[str, str]:
        self._check_cancel()
        ffmpeg_bin = get_ffmpeg_path()
        save_dir_str = str(self.save_dir).replace("\\", "/")
        downloaded_files = []

        def _hook(d: dict) -> None:
            self._check_cancel()
            status = d.get("status")
            if status == "downloading":
                now = time.time()
                if now - self._last_ui_ts < 0.25:
                    return
                self._last_ui_ts = now
                total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                dl = d.get("downloaded_bytes") or 0
                speed = d.get("speed") or 0
                speed_str = f"{speed / 1024 / 1024:.1f} MiB/s" if speed else "-"
                if total > 0:
                    pct = min(99.0, (dl / total) * 100.0)
                    self._progress(pct, f"최저화질/오디오 다운로드 중... ({speed_str})")
                else:
                    self._progress(0.0, f"다운로드 중... {dl / 1024 / 1024:.1f} MiB ({speed_str})")
            elif status == "finished":
                fn = d.get("filename")
                if fn:
                    downloaded_files.append(fn)
                self._progress(100.0, "다운로드 완료, 파일 확인 중...")

        # Audio-only stream preferred -> avoids video bandwidth/storage entirely!
        # Falls back to worst combined stream if site only provides muxed streams.
        fmt_str = "worstaudio[acodec!=none]/worstaudio/worst[acodec!=none]/worst"

        outtmpl = (
            f"{sanitize_name(forced_title)}.%(ext)s"
            if forced_title
            else "%(title)s [%(id)s].%(ext)s"
        )

        ydl_opts = {
            "format": fmt_str,
            "ffmpeg_location": ffmpeg_bin,
            "concurrent_fragment_downloads": self.thread_count,
            "nopart": True,
            "progress_hooks": [_hook],
            "quiet": True,
            "no_warnings": True,
            "logger": _YtdlpLogger(self.log_cb),
            "retries": 10,
            "fragment_retries": 10,
            "paths": {"home": save_dir_str, "temp": save_dir_str},
            "outtmpl": outtmpl,
            "restrictfilenames": False,
            "overwrites": True,
        }

        self._log("🔍 스트림 정보 분석 중 (오디오 전용 우선 / 최저 화질 모드)...")
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            self._check_cancel()

            is_playlist = (info.get("_type") == "playlist") or bool(info.get("entries"))
            raw_title = forced_title or info.get("title") or info.get("id") or "video"
            clean_title = sanitize_name(strip_part_suffix(raw_title))

            if is_playlist:
                entries_preview = [e for e in (info.get("entries") or []) if e]
                self._log(
                    f"📦 분할 VOD 감지 ({len(entries_preview)}개 파트) → 전체 파트 최저 화질 다운로드 후 자동 병합합니다: {clean_title}"
                )
            else:
                vcodec = info.get("vcodec", "none")
                acodec = info.get("acodec", "unknown")
                res_h = info.get("height")
                if vcodec == "none":
                    self._log(f"🎵 오디오 전용 스트림 선택됨 ({acodec}) → 빠른 다운로드 시작: {clean_title}")
                else:
                    self._log(f"📹 최저 화질 스트림 선택됨 ({res_h or '?'}p, {vcodec}/{acodec}) → 다운로드 시작: {clean_title}")

            # Perform actual download (downloads all entries if playlist/multi-part)
            info = ydl.extract_info(url, download=True)
            self._check_cancel()

            # Collect ALL downloaded files in exact entry order
            collected_paths: List[str] = []

            def _extract_entry_file(entry_dict: dict) -> Optional[str]:
                for item in entry_dict.get("requested_downloads") or []:
                    fp = item.get("filepath") or item.get("_filename")
                    if fp and os.path.exists(fp):
                        return os.path.abspath(fp)
                try:
                    cand = ydl.prepare_filename(entry_dict)
                    if cand and os.path.exists(cand):
                        return os.path.abspath(cand)
                except Exception:
                    pass
                return None

            if (info.get("_type") == "playlist") or info.get("entries"):
                for entry in info.get("entries") or []:
                    if not entry:
                        continue
                    fp = _extract_entry_file(entry)
                    if fp and fp not in collected_paths:
                        collected_paths.append(fp)
            else:
                fp = _extract_entry_file(info)
                if fp:
                    collected_paths.append(fp)

            # Fallback to progress_hook recorded filenames (preserving order)
            if not collected_paths and downloaded_files:
                for fp in downloaded_files:
                    abs_fp = os.path.abspath(fp)
                    if os.path.exists(abs_fp) and abs_fp not in collected_paths:
                        collected_paths.append(abs_fp)

        if not collected_paths:
            raise FileNotFoundError("다운로드된 파일을 찾을 수 없습니다.")

        # Multi-part VOD (e.g. SOOP part 1..N) -> merge into single continuous .m4a
        if len(collected_paths) > 1:
            merged_path, merged_title = merge_media_parts_audio(
                part_paths=collected_paths,
                out_dir=self.save_dir,
                base_title=clean_title,
                delete_parts=True,
                log_cb=self.log_cb,
                progress_cb=self.progress_cb,
                cancel_event=self.cancel_event,
            )
            return merged_path, merged_title

        final_path = collected_paths[0]
        size_mb = os.path.getsize(final_path) / (1024 * 1024)
        self._log(f"✅ 다운로드 완료: {os.path.basename(final_path)} ({size_mb:.1f} MB)")
        return final_path, clean_title

    # ------------------------------------------------------------------
    # Cime (ported from SDChan New_UI.py)
    # ------------------------------------------------------------------
    def _get_cime_info(self, url: str) -> Tuple[str, str]:
        self._log("🔍 씨미(Cime) 메타데이터 조회 중...")
        hdrs = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
            "Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.8",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        }
        res = requests.get(url, headers=hdrs, timeout=15)
        res.raise_for_status()
        page = res.text

        for pattern in (
            r'<script[^>]+class="__RUNE_DATA__"[^>]*>(.*?)</script>',
            r'<script[^>]+id="__RUNE_DATA__"[^>]*>(.*?)</script>',
            r'__RUNE_DATA__[^>]*>(.*?)</script>',
        ):
            m = re.search(pattern, page, flags=re.DOTALL)
            if m:
                try:
                    data = json.loads(m.group(1))
                    title = "Cime_Video"
                    stream_url = ""
                    if "/vods/" in url:
                        vod_data = data.get("args", [{}])[0].get("bodyData", {}).get("vod", {})
                        title = vod_data.get("title", "Cime_VOD")
                        stream_url = vod_data.get("playback", {}).get("url") or vod_data.get("playbackUrl", "")
                    elif "/clips/" in url:
                        cm = re.search(r"clips/([0-9]+)", url)
                        if cm:
                            cid = cm.group(1)
                            clips = data.get("args", [{}])[0].get("bodyData", {}).get("clips", [])
                            for clip in clips:
                                if str(clip.get("id", "")) == cid:
                                    title = clip.get("title", f"Cime_Clip_{cid}")
                                    stream_url = clip.get("playback", {}).get("url") or clip.get("playbackUrl", "")
                                    break
                    if stream_url:
                        self._log("✅ 씨미 __RUNE_DATA__ 파싱 성공")
                        return title, stream_url
                except Exception:
                    pass

        for json_pattern in (r'"vod"\s*:\s*(\{[\s\S]+?"playback"[\s\S]+?\})',):
            jm = re.search(json_pattern, page)
            if jm:
                try:
                    vod_obj = json.loads(jm.group(1))
                    stream_url = vod_obj.get("playback", {}).get("url") or vod_obj.get("playbackUrl", "")
                    if stream_url:
                        og = re.search(r'<meta[^>]+property=["\']og:title["\'][^>]+content=["\']([^"\']+)', page)
                        return (og.group(1) if og else "Cime_VOD"), stream_url
                except Exception:
                    pass

        for url_pattern in (
            r'["\']+(https://[^"\' ]+\.m3u8[^"\' ]*)["\' ]',
            r'["\']+(https://[^"\' ]+\.mp4[^"\' ]*)["\' ]',
        ):
            um = re.search(url_pattern, page)
            if um:
                og = re.search(r'<meta[^>]+property=["\']og:title["\'][^>]+content=["\']([^"\']+)', page)
                return (og.group(1) if og else "Cime_Video"), um.group(1)

        raise RuntimeError("씨미 스트림 URL을 페이지에서 찾을 수 없습니다.")

    def _download_cime(self, url: str) -> Tuple[str, str]:
        self._log("🚀 씨미(Cime) 최저화질 다운로드 모드...")
        title, stream_url = self._get_cime_info(url)
        clean_title = sanitize_name(title)
        if ".mp4" in stream_url.split("?")[0].lower():
            out_path = self.save_dir / f"{clean_title}.mp4"
            self._download_direct_file(stream_url, out_path)
            return str(out_path.resolve()), clean_title
        return self._download_ytdlp_lowest(stream_url, forced_title=clean_title)

    # ------------------------------------------------------------------
    # Chzzk (ported from SDChan New_UI.py with worst quality / audio-first)
    # ------------------------------------------------------------------
    def _get_chzzk_info(self, url: str) -> Tuple[str, str, str]:
        headers = {
            "User-Agent": "Mozilla/5.0",
            "Referer": "https://chzzk.naver.com/",
            "Accept": "application/json",
        }
        is_clip = "clips/" in url

        if is_clip:
            m = re.search(r"clips/([a-zA-Z0-9]+)", url)
            if not m:
                raise ValueError("잘못된 치지직 클립 URL입니다.")
            clip_id = m.group(1)
            self._log("🔍 치지직 클립 메타데이터 조회 중...")
            res = requests.get(
                f"https://api.chzzk.naver.com/service/v1/play-info/clip/{clip_id}",
                headers=headers,
                timeout=15,
            ).json()
            content = res.get("content") or {}
            title = content.get("contentTitle", f"Chzzk_Clip_{clip_id}")
            video_id = content.get("videoId")
            in_key = content.get("inKey")
            rewind_str = None
        else:
            video_no = url.rstrip("/").split("/")[-1].split("?")[0]
            self._log("🔍 치지직 VOD 메타데이터 조회 중...")
            res = requests.get(
                f"https://api.chzzk.naver.com/service/v2/videos/{video_no}",
                headers=headers,
                timeout=15,
            ).json()
            content = res.get("content") or {}
            if not content:
                raise RuntimeError("치지직 VOD 정보를 가져올 수 없습니다.")
            title = content.get("videoTitle", f"Chzzk_VOD_{video_no}")
            video_id = content.get("videoId")
            in_key = content.get("inKey")
            rewind_str = content.get("liveRewindPlaybackJson")

        selected_url = ""
        selected_res = "worst"
        hls_streams, mp4_videos = [], []

        if not in_key:
            if rewind_str:
                try:
                    rewind_data = json.loads(rewind_str)
                    for media in rewind_data.get("media", []):
                        if media.get("protocol") == "HLS" or media.get("path", "").strip().endswith(".m3u8"):
                            selected_url = media.get("path", "")
                            selected_res = "Rewind-Worst"
                            self._log("⚡ 치지직 Live Rewind(다시보기) 스트림 감지")
                            break
                except Exception:
                    pass
            if not selected_url:
                raise RuntimeError("치지직 비디오 정보(inKey/다시보기)를 찾을 수 없습니다.")
        else:
            vod_data = requests.get(
                f"https://apis.naver.com/rmcnmv/rmcnmv/vod/play/v2.0/{video_id}?key={in_key}",
                headers=headers,
                timeout=15,
            ).json()
            hls_streams = vod_data.get("streams", [])
            mp4_videos = vod_data.get("videos", {}).get("list", [])

        # Prefer lowest-resolution HLS (or MP4 fallback)
        if not selected_url and hls_streams:
            for hls in hls_streams:
                if hls.get("type") == "HLS" and "videos" in hls:
                    vids = sorted(
                        hls["videos"],
                        key=lambda x: x.get("encodingOption", {}).get("height", 9999),
                    )
                    sel = vids[0]  # Lowest resolution!
                    selected_url = sel["source"]
                    selected_res = f"{sel.get('encodingOption', {}).get('height', '?')}p"
                    for k in hls.get("keys", []):
                        if k.get("type") == "param":
                            sep = "&" if "?" in selected_url else "?"
                            selected_url += f"{sep}{k['name']}={k['value']}"
                    self._log(f"⚡ 치지직 최저 화질 HLS 선택: {selected_res}")
                    break

        if not selected_url and mp4_videos:
            vids = sorted(
                mp4_videos,
                key=lambda x: x.get("encodingOption", {}).get("height", 9999),
            )
            sel = vids[0]
            selected_url = sel["source"]
            selected_res = f"{sel.get('encodingOption', {}).get('height', '?')}p"
            self._log(f"ℹ️ 치지직 최저 화질 MP4 선택: {selected_res}")

        if not selected_url:
            raise RuntimeError("다운로드 가능한 치지직 스트림을 찾을 수 없습니다.")
        return title, selected_url, selected_res

    def _download_chzzk(self, url: str) -> Tuple[str, str]:
        self._log("🚀 치지직(Chzzk) 최저화질 다운로드 모드...")
        title, stream_url, stream_res = self._get_chzzk_info(url)
        self._check_cancel()
        clean_title = sanitize_name(title)
        out_path = self.save_dir / f"{clean_title}.mp4"

        if ".mp4" in stream_url.split("?")[0].lower():
            self._download_direct_file(
                stream_url,
                out_path,
                headers={"User-Agent": "Mozilla/5.0", "Referer": "https://chzzk.naver.com/"},
            )
            return str(out_path.resolve()), clean_title

        self._download_chzzk_hls_worst(stream_url, out_path)
        return str(out_path.resolve()), clean_title

    def _download_chzzk_hls_worst(self, master_url: str, final_path: Path) -> None:
        hdrs = {"User-Agent": "Mozilla/5.0", "Referer": "https://chzzk.naver.com/"}

        r = requests.get(master_url, headers=hdrs, timeout=15)
        r.raise_for_status()
        m_text = r.text
        m_query = urlparse(master_url).query

        chunklist_url = master_url
        if "#EXT-X-STREAM-INF" in m_text:
            lines = m_text.splitlines()
            # Check for audio-only media renditions first
            audio_uri = None
            for line in lines:
                if line.startswith("#EXT-X-MEDIA:") and "TYPE=AUDIO" in line and 'URI="' in line:
                    am = re.search(r'URI="([^"]+)"', line)
                    if am:
                        audio_uri = urljoin(master_url, am.group(1))
                        if m_query and "hdntl=" not in audio_uri and "hdnts=" not in audio_uri:
                            audio_uri += ("&" if "?" in audio_uri else "?") + m_query
                        break

            if audio_uri:
                chunklist_url = audio_uri
                self._log("🎵 치지직 오디오 전용 HLS 스트림 감지 → 오디오만 수집합니다!")
            else:
                variants = []
                for i, line in enumerate(lines):
                    if line.startswith("#EXT-X-STREAM-INF"):
                        rm = re.search(r"RESOLUTION=(\d+)x(\d+)", line)
                        h = int(rm.group(2)) if rm else 9999
                        bw_m = re.search(r"BANDWIDTH=(\d+)", line)
                        bw = int(bw_m.group(1)) if bw_m else 999999999
                        if i + 1 < len(lines):
                            v_url = urljoin(master_url, lines[i + 1].strip())
                            if m_query and "hdntl=" not in v_url and "hdnts=" not in v_url:
                                v_url += ("&" if "?" in v_url else "?") + m_query
                            variants.append({"url": v_url, "h": h, "bw": bw})
                if variants:
                    variants.sort(key=lambda x: (x["h"], x["bw"]))
                    sel = variants[0]
                    chunklist_url = sel["url"]
                    self._log(f"⚡ 치지직 최저 화질 매니페스트 선택: {sel['h']}p")

        r = requests.get(chunklist_url, headers=hdrs, timeout=15)
        r.raise_for_status()
        c_text = r.text
        c_query = urlparse(chunklist_url).query

        segments = []
        init_url = None
        lines = c_text.splitlines()
        for i, line in enumerate(lines):
            if line.startswith("#EXT-X-MAP:URI="):
                m_uri = re.search(r'URI="([^"]+)"', line)
                if m_uri:
                    init_url = urljoin(chunklist_url, m_uri.group(1))
                    if c_query and "hdntl=" not in init_url and "hdnts=" not in init_url:
                        init_url += ("&" if "?" in init_url else "?") + c_query
            elif line.startswith("#EXTINF:"):
                if i + 1 < len(lines) and not lines[i + 1].startswith("#"):
                    seg_url = urljoin(chunklist_url, lines[i + 1].strip())
                    if c_query and "hdntl=" not in seg_url and "hdnts=" not in seg_url:
                        seg_url += ("&" if "?" in seg_url else "?") + c_query
                    segments.append(seg_url)

        if not segments:
            raise RuntimeError("HLS 매니페스트에서 세그먼트를 찾을 수 없습니다.")

        # Store temporary segments inside downloads/ (never AppData/Local/Temp)
        work_dir = self.save_dir / f"chzzk_work_{os.getpid()}_{int(time.time())}"
        work_dir.mkdir(parents=True, exist_ok=True)
        total_items = len(segments) + (1 if init_url else 0)
        done_count = [0]
        count_lock = threading.Lock()

        try:
            download_list = []
            if init_url:
                download_list.append((init_url, work_dir / "init.m4v"))
            for idx, s_url in enumerate(segments):
                download_list.append((s_url, work_dir / f"seg_{idx:06d}.m4v"))

            self._log(f"📦 치지직 세그먼트 {total_items}개 수집 시작 ({self.thread_count} 스레드)...")

            def _worker(item):
                u, p = item
                for _ in range(3):
                    if self.cancel_event.is_set():
                        return False
                    try:
                        resp = requests.get(u, headers=hdrs, timeout=20)
                        resp.raise_for_status()
                        with open(p, "wb") as f:
                            f.write(resp.content)
                        with count_lock:
                            done_count[0] += 1
                            c = done_count[0]
                        now = time.time()
                        if now - self._last_ui_ts >= 0.25 or c == total_items:
                            self._last_ui_ts = now
                            self._progress(
                                (c / total_items) * 95.0,
                                f"치지직 세그먼트 다운로드 중... ({c}/{total_items})",
                            )
                        return True
                    except Exception:
                        time.sleep(1.0)
                return False

            with ThreadPoolExecutor(max_workers=self.thread_count) as ex:
                results = list(ex.map(_worker, download_list))

            self._check_cancel()
            if not all(results):
                raise RuntimeError("일부 치지직 세그먼트 다운로드에 실패했습니다.")

            self._progress(97.0, "세그먼트 병합 중...")
            with open(final_path, "wb") as f_out:
                if init_url:
                    init_p = work_dir / "init.m4v"
                    if init_p.exists():
                        with open(init_p, "rb") as f_in:
                            shutil.copyfileobj(f_in, f_out, length=1024 * 1024)
                for idx in range(len(segments)):
                    seg_p = work_dir / f"seg_{idx:06d}.m4v"
                    if seg_p.exists():
                        with open(seg_p, "rb") as f_in:
                            shutil.copyfileobj(f_in, f_out, length=1024 * 1024)

            fsize = final_path.stat().st_size
            if fsize < 1000:
                raise RuntimeError(f"병합 파일 크기가 비정상적으로 작습니다 ({fsize} bytes).")
            self._progress(100.0, "다운로드 완료")
            self._log(f"✅ 치지직 다운로드 완료: {final_path.name} ({fsize / 1024 / 1024:.1f} MB)")
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    def _download_direct_file(
        self,
        url: str,
        out_path: Path,
        headers: Optional[dict] = None,
    ) -> None:
        hdrs = headers or {"User-Agent": "Mozilla/5.0"}
        self._log(f"⬇️ 파일 다운로드 중: {out_path.name}")
        with requests.get(url, headers=hdrs, stream=True, timeout=30) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length") or 0)
            dl = 0
            with open(out_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 256):
                    self._check_cancel()
                    if chunk:
                        f.write(chunk)
                        dl += len(chunk)
                        now = time.time()
                        if now - self._last_ui_ts >= 0.25:
                            self._last_ui_ts = now
                            pct = (dl / total * 100.0) if total else 0.0
                            self._progress(pct, f"다운로드 중... {dl / 1024 / 1024:.1f} MiB")
        self._progress(100.0, "다운로드 완료")
        self._log(f"✅ 다운로드 완료: {out_path.name} ({out_path.stat().st_size / 1024 / 1024:.1f} MB)")
