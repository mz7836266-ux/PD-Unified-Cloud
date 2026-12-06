"""Runs on user's Windows machine after dependency installation."""
from pathlib import Path
import importlib
import sys
import subprocess

for mod in ('streamlit','numpy','pandas','pyarrow','cv2','mediapipe','matplotlib','soundfile','imageio_ffmpeg'):
    m = importlib.import_module(mod)
    print(mod, getattr(m,'__version__','loaded'))
import imageio_ffmpeg
import mediapipe as mp
model = Path(__file__).resolve().parent / 'vendor/blink_core/models/face_landmarker.task'
assert model.stat().st_size > 1000000
options = mp.tasks.vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(model)), running_mode=mp.tasks.vision.RunningMode.VIDEO, output_face_blendshapes=True, output_facial_transformation_matrixes=True)
with mp.tasks.vision.FaceLandmarker.create_from_options(options):
    print('Bundled face model initialized successfully.')
subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-version'], check=True, stdout=subprocess.DEVNULL)
from pdvoice.tasks import analyse_audio
from pdmm.blink_v030 import analyze_video_v030
from unified_core import build_combined_zip
print('Core imports and FFmpeg passed.')
