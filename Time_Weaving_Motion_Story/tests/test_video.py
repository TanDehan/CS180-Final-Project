from pathlib import Path

import cv2
import numpy as np

from test_api import request

ROOT = Path(__file__).resolve().parents[1]


def test_video_upload_and_playback(monkeypatch):
    from timeweave import video

    # Drop both anchor and consecutive-frame registration on three frames.
    register = video.camera_step
    last_frame = None
    index = -1

    def interrupted_registration(previous, frame, subject=None):
        nonlocal index, last_frame
        if frame is not last_frame:
            index += 1
            last_frame = frame
        if 48 <= index <= 50:
            return None
        return register(previous, frame, subject)

    monkeypatch.setattr(video, "camera_step", interrupted_registration)
    source = ROOT / "assets/demo_runner.mp4"
    response = request("POST", "/api/process", data={"output_mode": "video", "moments": "3"},
                       files={"file": (source.name, source.read_bytes(), "video/mp4")})
    assert response.status_code == 200, response.text
    result = response.json()
    job = result["job_id"]
    try:
        stages = result["inspection"]
        assert len(stages["frames"]) == result["frames"]
        assert request("GET", f"/results/{job}/" + stages["video"]).status_code == 200
        for detail in stages["frames"][48:51]:
            assert detail["echoes"] and not detail["saved"]
            assert "retaining earlier poses" in detail["mask"]
        for index, detail in enumerate(stages["frames"]):
            for source_index in detail["echoes"]:
                assert source_index < index and stages["frames"][source_index]["saved"]
        assert any(detail["echoes"] for detail in stages["frames"])
        assert result["frames"] == 144
        assert abs(result["duration"] - 6) < 0.01
        assert request("GET", f"/results/{job}/trail.mp4").status_code == 200
        output = cv2.VideoCapture(str(ROOT / "outputs" / job / "trail.mp4"))
        original = cv2.VideoCapture(str(source))
        try:
            for capture in (output, original):
                capture.set(cv2.CAP_PROP_POS_FRAMES, 18)
            ok1, rendered = output.read()
            ok2, frame = original.read()
            assert ok1 and ok2
            # At frame 18 the runner has moved on from the left side of the road.
            difference = cv2.absdiff(rendered, frame)[150:280, 50:190]
            assert np.count_nonzero(difference.max(axis=2) > 25) > 300
        finally:
            output.release()
            original.release()
    finally:
        request("DELETE", "/api/results/" + job)


def test_saturated_fill_stays_inside_silhouette():
    from timeweave.video import paint_ghost
    gray = np.full((20, 20), 90, np.uint8)
    mask = np.zeros_like(gray)
    mask[5:15, 5:15] = 255
    for background in (25, 220):
        result = np.full((20, 20, 3), background, np.float32)
        paint_ghost(result, gray, mask, 0, 0, 8, 0.9)
        assert np.all(result[4, 9] == background)
        assert np.ptp(result[10, 10]) > 100
        assert np.all(result[0, 0] == background)
