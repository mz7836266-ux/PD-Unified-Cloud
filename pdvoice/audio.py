"""音频读取：WAV 优先，soundfile/ffmpeg 作为可选扩展。

设计原则：
- 核心只依赖 numpy + Python 标准库，离线也能跑；
- 浏览器录音（st.audio_input）产出 PCM WAV，用标准库即可解码；
- 手机常见的 m4a/mp3 在安装了 soundfile 或 imageio-ffmpeg 时自动转码；
- 任何失败都抛出中文错误，界面可以直接展示给采集人员。
"""
from __future__ import annotations

import io
import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import TARGET_SR

# 允许直接上传的容器格式；视频只提取音轨，不保存画面。
VIDEO_SUFFIXES = {
    ".mp4", ".m4v", ".mov", ".mkv", ".avi", ".webm", ".wmv", ".flv",
    ".3gp", ".mts", ".m2ts", ".mpg", ".mpeg", ".ts", ".ogv",
}
_AUDIO_SUFFIXES = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac", ".opus", ".wma"}


def is_video_filename(filename: str) -> bool:
    """按扩展名判断是否为视频容器（不读取文件内容）。"""
    return Path(filename).suffix.lower() in VIDEO_SUFFIXES


def is_media_filename(filename: str) -> bool:
    suffix = Path(filename).suffix.lower()
    return suffix in VIDEO_SUFFIXES or suffix in _AUDIO_SUFFIXES


class AudioError(RuntimeError):
    """音频无法读取或格式不支持。"""


@dataclass
class AudioData:
    samples: np.ndarray          # float32，单声道，取值约 [-1, 1]
    sample_rate: int
    source_name: str = "audio"

    @property
    def duration_s(self) -> float:
        return float(len(self.samples) / self.sample_rate) if self.sample_rate else 0.0

    @property
    def peak(self) -> float:
        return float(np.max(np.abs(self.samples))) if self.samples.size else 0.0


def _as_mono(samples: np.ndarray) -> np.ndarray:
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim == 2:
        # soundfile 的 shape 是 (frames, channels)
        if samples.shape[1] == 0:
            raise AudioError("音频没有声道数据。")
        samples = samples.mean(axis=1)
    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    if samples.size == 0:
        raise AudioError("音频为空。")
    if not np.all(np.isfinite(samples)):
        finite = samples[np.isfinite(samples)]
        if finite.size == 0:
            raise AudioError("音频全部为无效数值。")
        samples = np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return samples


def _read_wav_stdlib(data: bytes) -> tuple[np.ndarray, int]:
    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            channels = wf.getnchannels()
            width = wf.getsampwidth()
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            compression = wf.getcomptype()
            raw = wf.readframes(n_frames)
    except wave.Error as exc:
        raise AudioError(f"无法解析 WAV：{exc}") from exc

    if compression != "NONE":
        raise AudioError("暂不支持压缩 WAV，请导出为 PCM WAV。")
    if n_frames <= 0 or sr <= 0:
        raise AudioError("WAV 没有有效采样。")

    if width == 1:
        values = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        values = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v & 0x800000, v - 0x1000000, v)
        values = v.astype(np.float32) / 8388608.0
    elif width == 4:
        values = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise AudioError(f"不支持的 WAV 位深：{width * 8} bit。")

    if channels > 1:
        values = values.reshape(-1, channels).mean(axis=1)
    return _as_mono(values), int(sr)


def _read_with_soundfile(data: bytes) -> tuple[np.ndarray, int] | None:
    try:
        import soundfile as sf  # type: ignore
    except Exception:
        return None
    try:
        samples, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except Exception:
        return None
    return _as_mono(samples), int(sr)


def _ffmpeg_executable() -> str | None:
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def _read_with_ffmpeg(data: bytes, suffix: str, source_kind: str = "audio") -> tuple[np.ndarray, int]:
    exe = _ffmpeg_executable()
    if not exe:
        if source_kind == "video":
            raise AudioError(
                "当前环境缺少 ffmpeg，无法从视频提取音轨。请安装 imageio-ffmpeg，"
                "或先单独上传音频文件。"
            )
        raise AudioError(
            "当前格式需要 ffmpeg 转码。请上传 WAV，或安装 soundfile / imageio-ffmpeg 后重试。"
        )
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix or ".media") as f:
            f.write(data)
            temp_path = f.name
        proc = subprocess.run(
            [exe, "-v", "error", "-i", temp_path, "-vn", "-ac", "1",
             "-ar", str(TARGET_SR), "-f", "wav", "pipe:1"],
            capture_output=True,
            check=False,
        )
        detail = proc.stderr.decode("utf-8", errors="replace")[:500]
        if proc.returncode != 0 or not proc.stdout:
            lowered = detail.lower()
            no_audio = (
                "does not contain any stream" in lowered
                or "matches no streams" in lowered
                or "output file #0 does not contain any stream" in lowered
                or "could not find codec parameters" in lowered
                or "stream map" in lowered and "matches no streams" in lowered
            )
            if source_kind == "video" and no_audio:
                raise AudioError(
                    "该视频没有可用的音频轨道。请换一个包含声音的视频，"
                    "或单独上传音频文件。"
                )
            raise AudioError(f"ffmpeg 转码失败：{detail or '未知错误'}")
        samples, sr = _read_wav_stdlib(proc.stdout)
        return samples, sr
    finally:
        if temp_path:
            Path(temp_path).unlink(missing_ok=True)


def load_audio_bytes(data: bytes, filename: str = "audio") -> AudioData:
    """从内存字节读取音频；视频自动提取第一条音轨。

    视频容器统一走 ffmpeg（安装 imageio-ffmpeg 即可，requirements.txt 已包含），
    不依赖系统 ffmpeg。音频仍优先走标准库/soundfile，最后才用 ffmpeg 转码。
    """
    if not data:
        raise AudioError("上传的音频/视频为空。")

    suffix = Path(filename).suffix.lower() or ".wav"

    # 视频：显式走 ffmpeg 提取音轨，避免不同 libsndfile 构建的行为差异。
    if suffix in VIDEO_SUFFIXES:
        samples, sr = _read_with_ffmpeg(data, suffix, source_kind="video")
        return AudioData(samples, sr, filename)

    # WAV 优先走标准库：无第三方依赖，且浏览器录音就是 PCM WAV。
    if suffix == ".wav":
        try:
            samples, sr = _read_wav_stdlib(data)
            return AudioData(samples, sr, filename)
        except AudioError:
            pass

    decoded = _read_with_soundfile(data)
    if decoded is not None:
        samples, sr = decoded
        return AudioData(samples, sr, filename)

    if suffix == ".wav":
        # 再试一次，把标准库的具体错误抛出来，便于定位
        samples, sr = _read_wav_stdlib(data)
        return AudioData(samples, sr, filename)

    samples, sr = _read_with_ffmpeg(data, suffix, source_kind="audio")
    return AudioData(samples, sr, filename)


def load_audio_file(path: str | Path) -> AudioData:
    p = Path(path)
    if not p.exists():
        raise AudioError(f"找不到音频文件：{p}")
    return load_audio_bytes(p.read_bytes(), p.name)


def wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    """把单声道样本编码成 16-bit PCM WAV 字节。"""
    x = _as_mono(samples)
    x = np.clip(x, -1.0, 1.0)
    pcm = np.round(x * 32767.0).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())
    return buffer.getvalue()


def write_wav(path: str | Path, samples: np.ndarray, sample_rate: int) -> Path:
    """写 16-bit PCM 单声道 WAV，供合成信号、测试和演示使用。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(wav_bytes(samples, sample_rate))
    return p


def clipping_fraction(samples: np.ndarray, threshold: float = 0.999) -> float:
    x = np.asarray(samples, dtype=np.float32)
    if x.size == 0:
        return 0.0
    return float(np.mean(np.abs(x) >= threshold))
