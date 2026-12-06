"""Phase 0 音视频探测与转码最小工具。

注意：`imageio-ffmpeg` 只提供 ffmpeg，不提供 ffprobe；这里先用 OpenCV 探测视频，
用 ffmpeg 抽取音频。正式项目需要固定 ffmpeg/ffprobe 版本并记录。
"""
from __future__ import annotations

import os
import shutil
import subprocess
import wave
from pathlib import Path

from .config import PROJECT_ROOT


def find_ffmpeg() -> Path | None:
    env = os.environ.get("PDMM_FFMPEG")
    if env and Path(env).exists():
        return Path(env)
    local = PROJECT_ROOT / "tools" / "ffmpeg.exe"
    if local.exists():
        return local
    found = shutil.which("ffmpeg")
    if found:
        return Path(found)
    try:
        import imageio_ffmpeg
        candidate = Path(imageio_ffmpeg.get_ffmpeg_exe())
        if candidate.is_file():
            return candidate
    except Exception:
        pass
    return None


def probe_video(path: str | Path) -> dict:
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        opened = bool(cap.isOpened())
        fps = float(cap.get(cv2.CAP_PROP_FPS)) if opened else None
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if opened else None
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if opened else None
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if opened else None
    finally:
        cap.release()
    duration = (frames / fps) if opened and fps and frames is not None else None
    return {
        "path": str(path),
        "opened": opened,
        "fps": fps,
        "frame_count": frames,
        "width": width,
        "height": height,
        "duration_s": duration,
    }


def probe_wav(path: str | Path) -> dict:
    with wave.open(str(path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        channels = wf.getnchannels()
        width = wf.getsampwidth()
    return {
        "path": str(path),
        "sample_rate": rate,
        "channels": channels,
        "sample_width": width,
        "frame_count": frames,
        "duration_s": frames / rate if rate else None,
    }


def extract_audio(video: str | Path, out_wav: str | Path, ffmpeg: Path | None = None) -> dict:
    exe = ffmpeg or find_ffmpeg()
    if not exe:
        return {"ok": False, "error": "找不到 ffmpeg"}
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [str(exe), "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000",
         "-c:a", "pcm_s16le", str(out_wav)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0 or not out_wav.exists():
        return {"ok": False, "error": proc.stderr[-800:]}
    return {"ok": True, "ffmpeg": str(exe), "out": str(out_wav), "audio": probe_wav(out_wav)}


def make_test_av(out_mp4: str | Path, duration_s: float = 3.0) -> dict:
    """生成 3 s 测试音视频（彩条 + 1 kHz），用于探测/抽音频链路。"""
    exe = find_ffmpeg()
    if not exe:
        return {"ok": False, "error": "找不到 ffmpeg"}
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [str(exe), "-y",
         "-f", "lavfi", "-i", "testsrc=size=640x360:rate=30",
         "-f", "lavfi", "-i", "sine=frequency=1000:sample_rate=48000",
         "-t", str(duration_s),
         "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-shortest", str(out_mp4)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0 or not out_mp4.exists():
        return {"ok": False, "error": proc.stderr[-800:]}
    return {"ok": True, "ffmpeg": str(exe), "out": str(out_mp4)}
