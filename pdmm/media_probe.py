"""音视频探测：优先项目 tools/ffprobe，缺失时用 ffmpeg + OpenCV 回退。

项目 tools/ 固定一份独立 ffmpeg；当前没有 ffprobe，回退路径会在结果中标记
`probe_source="ffmpeg_fallback+opencv"`，不假装是 ffprobe 的结果。
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT

TOOLS_DIR = PROJECT_ROOT / "tools"


class MediaProbeError(RuntimeError):
    pass


def find_tool(name: str) -> Path | None:
    env_key = {"ffmpeg": "PDMM_FFMPEG", "ffprobe": "PDMM_FFPROBE"}.get(name)
    if env_key and os.environ.get(env_key):
        candidate = Path(os.environ[env_key])
        if candidate.exists():
            return candidate
    candidate = TOOLS_DIR / f"{name}.exe"
    if candidate.exists():
        return candidate
    found = shutil.which(name)
    if found:
        return Path(found)
    if name == "ffmpeg":
        from .avprobe import find_ffmpeg
        return find_ffmpeg()
    return None


def tool_version(path: Path | None) -> dict:
    if path is None:
        return {"path": None, "version": None}
    proc = subprocess.run(
        [str(path), "-version"], capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )
    first = (proc.stdout or proc.stderr or "").splitlines()
    return {"path": str(path), "version": first[0] if first else None}


def _parse_rate(value: str) -> float | None:
    try:
        if "/" in value:
            num, den = value.split("/", 1)
            return float(num) / float(den) if float(den) else None
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _probe_with_ffprobe(path: Path, ffprobe: Path) -> dict:
    proc = subprocess.run(
        [str(ffprobe), "-v", "error", "-print_format", "json",
         "-show_format", "-show_streams", str(path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if proc.returncode != 0:
        raise MediaProbeError(proc.stderr[-800:] or "ffprobe 失败")
    data = json.loads(proc.stdout)
    video = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    audio = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    result: dict[str, Any] = {
        "path": str(path), "probe_source": "ffprobe",
        "format_duration_s": float(data.get("format", {}).get("duration", 0) or 0) or None,
        "video": None, "audio": None, "warnings": [],
    }
    if video:
        fps = _parse_rate(video.get("avg_frame_rate", "")) or _parse_rate(video.get("r_frame_rate", ""))
        result["video"] = {
            "width": int(video.get("width", 0) or 0),
            "height": int(video.get("height", 0) or 0),
            "fps": fps,
            "frame_count": int(video.get("nb_frames", 0) or 0) or None,
            "start_time_s": float(video.get("start_time", 0) or 0),
            "duration_s": float(video.get("duration", 0) or 0) or None,
        }
    if audio:
        result["audio"] = {
            "sample_rate": int(audio.get("sample_rate", 0) or 0),
            "channels": int(audio.get("channels", 0) or 0),
            "start_time_s": float(audio.get("start_time", 0) or 0),
            "duration_s": float(audio.get("duration", 0) or 0) or None,
        }
    return result


def _probe_with_fallback(path: Path, ffmpeg: Path | None) -> dict:
    import cv2

    warnings: list[str] = ["ffprobe 不可用，使用 ffmpeg+OpenCV 回退，开始时间/流偏移不精确。"]
    result: dict[str, Any] = {
        "path": str(path), "probe_source": "ffmpeg_fallback+opencv",
        "format_duration_s": None, "video": None, "audio": None, "warnings": warnings,
    }
    cap = cv2.VideoCapture(str(path))
    try:
        if cap.isOpened():
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration = frames / fps if fps > 0 else None
            result["video"] = {
                "width": width, "height": height, "fps": fps,
                "frame_count": frames, "start_time_s": None, "duration_s": duration,
            }
            if duration:
                result["format_duration_s"] = duration
    finally:
        cap.release()

    if ffmpeg:
        proc = subprocess.run(
            [str(ffmpeg), "-hide_banner", "-i", str(path)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        stderr = proc.stderr or ""
        match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
        if match:
            h, m, s = match.groups()
            result["format_duration_s"] = int(h) * 3600 + int(m) * 60 + float(s)
        audio_match = re.search(r"Audio:.*?(\d+)\s*Hz,\s*(mono|stereo|[\d.]+(?:\\(.*?\\))?)", stderr)
        if audio_match:
            channels_text = audio_match.group(2)
            channels = 1 if channels_text.startswith("mono") else 2 if channels_text.startswith("stereo") else None
            result["audio"] = {
                "sample_rate": int(audio_match.group(1)),
                "channels": channels,
                "start_time_s": None,
                "duration_s": result["format_duration_s"],
            }
    if path.suffix.lower() == ".wav":
        result["audio"] = probe_wav(path)
    return result


def probe_wav(path: str | Path) -> dict:
    with wave.open(str(path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        channels = wf.getnchannels()
        width = wf.getsampwidth()
    return {
        "sample_rate": rate, "channels": channels, "sample_width": width,
        "frame_count": frames, "duration_s": frames / rate if rate else None,
    }


def probe_media(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise MediaProbeError(f"文件不存在：{path}")
    ffprobe = find_tool("ffprobe")
    if ffprobe:
        return _probe_with_ffprobe(path, ffprobe)
    return _probe_with_fallback(path, find_tool("ffmpeg"))


def check_video_fps(path: str | Path, expected: float = 30.0,
                    tolerance: float = 1.0) -> dict:
    info = probe_media(path)
    video = info.get("video") or {}
    fps = video.get("fps")
    ok = bool(fps is not None and abs(float(fps) - expected) <= tolerance)
    return {
        "ok": ok, "fps": fps, "expected": expected, "tolerance": tolerance,
        "frame_count": video.get("frame_count"),
        "duration_s": video.get("duration_s"),
        "probe_source": info.get("probe_source"),
        "warnings": info.get("warnings", []),
    }


def extract_audio(video: str | Path, out_wav: str | Path) -> dict:
    ffmpeg = find_tool("ffmpeg")
    if not ffmpeg:
        raise MediaProbeError("找不到 ffmpeg")
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [str(ffmpeg), "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000",
         "-c:a", "pcm_s16le", str(out_wav)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if proc.returncode != 0 or not out_wav.exists():
        raise MediaProbeError(proc.stderr[-800:] or "音频抽取失败")
    return {"path": str(out_wav), "audio": probe_wav(out_wav)}


def make_test_video(out_path: str | Path, duration_s: float = 2.0) -> dict:
    ffmpeg = find_tool("ffmpeg")
    if not ffmpeg:
        raise MediaProbeError("找不到 ffmpeg")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [str(ffmpeg), "-y",
         "-f", "lavfi", "-i", "testsrc=size=640x360:rate=30",
         "-f", "lavfi", "-i", "sine=frequency=1000:sample_rate=48000",
         "-t", str(duration_s), "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-shortest", str(out_path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if proc.returncode != 0:
        raise MediaProbeError(proc.stderr[-800:] or "测试视频生成失败")
    return {"path": str(out_path), "ffmpeg": str(ffmpeg)}
