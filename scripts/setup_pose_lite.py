"""Install the official MediaPipe Pose Landmarker Lite *model file*.

Run from project root:
    python -m pip install mediapipe
    python scripts/setup_pose_lite.py

The model is distributed by Google and is not bundled with this code.
"""
from pathlib import Path
from urllib.request import urlopen
import shutil

MODEL_URL = ('https://storage.googleapis.com/mediapipe-models/'
             'pose_landmarker/pose_landmarker_lite/float16/1/'
             'pose_landmarker_lite.task')
TARGET = Path(__file__).resolve().parents[1] / 'timeweave' / 'models' / 'pose_landmarker_lite.task'


def main():
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if TARGET.is_file() and TARGET.stat().st_size > 100_000:
        print(f'Pose model already present: {TARGET}')
        return
    tmp = TARGET.with_suffix('.part')
    try:
        with urlopen(MODEL_URL,timeout=30) as response, tmp.open('wb') as destination:
            shutil.copyfileobj(response,destination)
        if tmp.stat().st_size < 100_000:
            raise ValueError('Model download was incomplete.')
        tmp.replace(TARGET)
        print(f'Pose Landmarker Lite downloaded: {TARGET}')
    except Exception:
        tmp.unlink(missing_ok=True)
        print(f'Download manually if needed: {MODEL_URL}')
        raise

if __name__=='__main__':
    main()
