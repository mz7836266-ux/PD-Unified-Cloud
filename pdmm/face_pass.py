"""Face Pass：一次 MediaPipe Face Landmarker 扫描，输出 EAR、关键点、blendshape、头部姿态。

只做“采数据”，不做表情解释；未来面部表情分析直接复用这里的 NPZ/CSV，
不再重复扫描。丢失人脸的帧保留为 face_detected=False + NaN，不用前一帧填充。
"""
from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .blink_adapter import load_blink_core
from .config import BLINK_ROOT, VERSION

# 眼、眉、鼻、唇、下颌、脸颊；完整 478 点另存 NPZ。
SELECTED_LANDMARKS = tuple(sorted(set(
    (33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380,
     70, 63, 105, 66, 107, 55, 336, 296, 334, 293, 300, 285,
     1, 2, 98, 327, 168, 6, 197, 195,
     61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318,
     402, 317, 14, 87, 178, 88, 95, 185, 40, 39, 37, 0, 267, 269, 270, 409,
     152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
     50, 101, 36, 330, 280, 425, 205, 266)
)))


class FacePassError(RuntimeError):
    """视频无法完成 Face Pass。"""


@dataclass
class FacePassResult:
    frames: pd.DataFrame
    landmarks: np.ndarray              # (n, 478, 3), NaN for missing
    transformation_matrices: np.ndarray  # (n, 4, 4), NaN for missing
    blendshapes: np.ndarray            # (n, n_blendshapes), NaN for missing
    blendshape_names: list[str]
    fps: float
    fps_nominal: float
    width: int
    height: int
    duration_s: float
    timestamp_source: str
    face_detection_ratio: float
    video_path: str
    model_sha256: str

    def artifacts(self) -> dict[str, bytes]:
        buffer = io.BytesIO()
        np.savez_compressed(
            buffer,
            landmarks=self.landmarks,
            transformation_matrices=self.transformation_matrices,
            blendshapes=self.blendshapes,
            blendshape_names=np.asarray(self.blendshape_names, dtype=object),
            frame_index=self.frames["frame_index"].to_numpy(dtype=int),
            time_sec=self.frames["time_sec"].to_numpy(dtype=float),
            face_detected=self.frames["face_detected"].to_numpy(dtype=bool),
        )
        metadata = {
            "software_version": VERSION,
            "video_path": self.video_path,
            "fps_nominal": self.fps_nominal,
            "fps_effective": self.fps,
            "width": self.width,
            "height": self.height,
            "duration_s": self.duration_s,
            "timestamp_source": self.timestamp_source,
            "face_detection_ratio": self.face_detection_ratio,
            "frame_count": len(self.frames),
            "face_detected_frames": int(self.frames["face_detected"].sum()),
            "model_sha256": self.model_sha256,
            "selected_landmarks": list(SELECTED_LANDMARKS),
            "blendshape_names": self.blendshape_names,
        }
        return {
            "face_frames.csv": self.frames.to_csv(index=False).encode("utf-8-sig"),
            "face_landmarks.npz": buffer.getvalue(),
            "face_pass_metadata.json": json.dumps(
                metadata, ensure_ascii=False, indent=2
            ).encode("utf-8"),
        }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _as_matrix(value) -> np.ndarray:
    if value is None:
        return np.full((4, 4), np.nan, dtype=np.float64)
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape == (4, 4):
        return matrix
    if matrix.shape == (3, 4):
        out = np.eye(4)
        out[:3, :4] = matrix
        return out
    return np.full((4, 4), np.nan, dtype=np.float64)


def head_pose_angles(matrix: np.ndarray) -> tuple[float, float, float]:
    """近似头部姿态角（度）。matrix 为 4×4；无效时返回 NaN。"""
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        return float("nan"), float("nan"), float("nan")
    rotation = matrix[:3, :3]
    try:
        result = cv2.RQDecomp3x3(rotation)
        angles = result[0]
    except cv2.error:
        return float("nan"), float("nan"), float("nan")
    pitch, yaw, roll = (float(v) for v in angles)
    return pitch, yaw, roll


def _ear_from_landmarks(landmarks, width: int, height: int) -> tuple[float, float, float]:
    core = load_blink_core()
    if landmarks is None or len(landmarks) <= max(max(core.LEFT_EYE_IDX), max(core.RIGHT_EYE_IDX)):
        return float("nan"), float("nan"), float("nan")
    left = core.calculate_ear(landmarks, core.LEFT_EYE_IDX, width, height)
    right = core.calculate_ear(landmarks, core.RIGHT_EYE_IDX, width, height)
    mean = (left + right) / 2.0 if np.isfinite(left) and np.isfinite(right) else float("nan")
    return left, right, mean


def _blendshape_scores(blendshapes) -> dict[str, float]:
    if not blendshapes:
        return {}
    return {str(item.category_name): float(item.score) for item in blendshapes}


def _frame_record(landmarks, blendshapes, matrix_value, width: int, height: int,
                  frame_index: int, capture_ms: float):
    """把一帧的 MediaPipe 输出转成行、完整关键点、矩阵、blendshape 字典。

    纯函数，便于用合成关键点测试，不依赖摄像头/视频。
    """
    core = load_blink_core()
    detected = bool(landmarks) and len(landmarks) > max(
        max(core.LEFT_EYE_IDX), max(core.RIGHT_EYE_IDX)
    )
    left_ear, right_ear, mean_ear = _ear_from_landmarks(landmarks, width, height)
    row: dict = {
        "frame_index": frame_index,
        "capture_time_ms": capture_ms,
        "face_detected": detected,
        "left_ear": left_ear,
        "right_ear": right_ear,
        "mean_ear": mean_ear,
    }
    full_landmarks = np.full((478, 3), np.nan, dtype=np.float32)
    matrix = _as_matrix(matrix_value)
    blendshape_dict: dict[str, float] = {}
    if landmarks:
        for index, point in enumerate(landmarks[:478]):
            full_landmarks[index] = (float(point.x), float(point.y), float(point.z))
        for index in SELECTED_LANDMARKS:
            if index < len(landmarks):
                point = landmarks[index]
                row[f"lm_{index}_x"] = float(point.x)
                row[f"lm_{index}_y"] = float(point.y)
                row[f"lm_{index}_z"] = float(point.z)
        pitch, yaw, roll = head_pose_angles(matrix)
        row["pitch_deg"], row["yaw_deg"], row["roll_deg"] = pitch, yaw, roll
        if len(landmarks) > 234 and len(landmarks) > 454:
            dx = (landmarks[234].x - landmarks[454].x) * width
            dy = (landmarks[234].y - landmarks[454].y) * height
            row["face_width_px"] = float(np.hypot(dx, dy))
        if len(landmarks) > 10 and len(landmarks) > 152:
            dx = (landmarks[10].x - landmarks[152].x) * width
            dy = (landmarks[10].y - landmarks[152].y) * height
            row["face_height_px"] = float(np.hypot(dx, dy))
        blendshape_dict = _blendshape_scores(blendshapes)
        row.update({f"blend_{key}": value for key, value in blendshape_dict.items()})
    return row, full_landmarks, matrix, blendshape_dict


def _relative_times(capture_ms: list[float], fps: float) -> tuple[np.ndarray, str, float]:
    values = np.asarray(capture_ms, dtype=float)
    if values.size >= 2 and np.isfinite(values).all() and np.all(np.diff(values) > 0):
        times = (values - values[0]) / 1000.0
        source = "container_pts"
    else:
        times = np.arange(values.size, dtype=float) / max(fps, 1.0)
        source = "frame_count_fallback"
    effective = 1.0 / float(np.median(np.diff(times))) if len(times) > 1 else fps
    return times, source, effective


def extract_face_pass(video_path: str | Path, model_path: str | Path | None = None,
                      max_frames: int | None = None,
                      progress_callback=None) -> FacePassResult:
    import mediapipe as mp

    video_path = Path(video_path)
    if not video_path.exists():
        raise FacePassError(f"视频不存在：{video_path}")
    core = load_blink_core()
    model = Path(model_path) if model_path else BLINK_ROOT / "models" / "face_landmarker.task"
    if not model.exists():
        model = core.ensure_face_model()
    if not model.exists():
        raise FacePassError(f"找不到 Face Landmarker 模型：{model}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FacePassError("OpenCV 无法打开视频，请确认编码为 H.264 MP4。")
    nominal_fps_value = float(cap.get(cv2.CAP_PROP_FPS))
    nominal_fps = nominal_fps_value if np.isfinite(nominal_fps_value) and 1 <= nominal_fps_value <= 300 else 30.0
    expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0 else 0

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )

    rows: list[dict] = []
    landmark_list: list[np.ndarray] = []
    matrix_list: list[np.ndarray] = []
    blendshape_dicts: list[dict[str, float]] = []
    capture_ms_list: list[float] = []
    last_ms = -1
    frame_index = 0
    width = height = 0
    try:
        with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                height, width = bgr.shape[:2]
                capture_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
                capture_ms_list.append(capture_ms)
                if not np.isfinite(capture_ms) or capture_ms < 0:
                    capture_ms = frame_index * 1000.0 / nominal_fps
                timestamp_ms = max(int(round(capture_ms)), last_ms + 1)
                last_ms = timestamp_ms
                rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect_for_video(image, timestamp_ms)

                landmarks = result.face_landmarks[0] if result.face_landmarks else None
                blendshapes = result.face_blendshapes[0] if result.face_blendshapes else None
                matrix_value = (
                    result.facial_transformation_matrixes[0]
                    if result.facial_transformation_matrixes else None
                )
                row, full_landmarks, matrix, blendshape_dict = _frame_record(
                    landmarks, blendshapes, matrix_value, width, height,
                    frame_index, capture_ms,
                )
                rows.append(row)
                landmark_list.append(full_landmarks)
                matrix_list.append(matrix)
                blendshape_dicts.append(blendshape_dict)
                frame_index += 1
                if progress_callback and frame_index % 5 == 0:
                    progress_callback(frame_index, expected)
                if max_frames is not None and frame_index >= max_frames:
                    break
    finally:
        cap.release()

    if frame_index == 0:
        raise FacePassError("视频没有读取到有效帧。")
    detected_count = sum(1 for row in rows if row["face_detected"])
    if detected_count == 0:
        raise FacePassError("未检测到人脸。请检查正面角度、光照、遮挡和视频编码。")

    fps_nominal = nominal_fps
    times, timestamp_source, effective_fps = _relative_times(capture_ms_list, nominal_fps)
    for row, time_sec in zip(rows, times):
        row["time_sec"] = float(time_sec)
    frames = pd.DataFrame(rows)
    # 稳定的列顺序：标量字段在前，关键点/ blendshape 在后。
    front = ["frame_index", "time_sec", "capture_time_ms", "face_detected",
             "left_ear", "right_ear", "mean_ear", "pitch_deg", "yaw_deg", "roll_deg",
             "face_width_px", "face_height_px"]
    ordered = [column for column in front if column in frames.columns] + [
        column for column in frames.columns if column not in front
    ]
    frames = frames[ordered]

    blendshape_names: list[str] = []
    for scores in blendshape_dicts:
        for name in scores:
            if name not in blendshape_names:
                blendshape_names.append(name)
    blendshapes = np.full((len(rows), len(blendshape_names)), np.nan, dtype=np.float32)
    name_index = {name: index for index, name in enumerate(blendshape_names)}
    for row_index, scores in enumerate(blendshape_dicts):
        for name, value in scores.items():
            blendshapes[row_index, name_index[name]] = value

    duration = float(times[-1] + (np.median(np.diff(times)) if len(times) > 1 else 1.0 / effective_fps))
    return FacePassResult(
        frames=frames,
        landmarks=np.asarray(landmark_list, dtype=np.float32),
        transformation_matrices=np.asarray(matrix_list, dtype=np.float64),
        blendshapes=blendshapes,
        blendshape_names=blendshape_names,
        fps=float(effective_fps),
        fps_nominal=float(fps_nominal),
        width=int(width),
        height=int(height),
        duration_s=duration,
        timestamp_source=timestamp_source,
        face_detection_ratio=detected_count / len(rows),
        video_path=str(video_path),
        model_sha256=_sha256(model),
    )
