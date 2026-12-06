from pathlib import Path

import cv2
import numpy as np

from tests.test_api import request

ROOT = Path(__file__).resolve().parents[1]


def test_video_upload_and_playback(monkeypatch):
    from timeweave import video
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
        # Superspeed must NOT create discrete, recognizable ghost poses.
        assert not any(detail["saved"] or detail["echoes"] for detail in stages["frames"])
        assert max(detail["streak_contraction"] for detail in stages["frames"]) > .9
        assert result["peak_visible_afterimages"] == 0
        assert result["activation_window"] is None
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
            difference = cv2.absdiff(rendered, frame)
            # The streak changes moving-object regions, not normal sky colors.
            assert np.count_nonzero(difference[150:280].max(axis=2)>25) > 300
            assert np.mean(difference[:60]) < 6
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
        paint_ghost(result, gray, mask, 0, 0.9)
        assert np.all(result[4, 9] == background)
        assert np.ptp(result[10, 10]) > 100
        assert np.all(result[0, 0] == background)


def test_fast_sam_demo_renders_tracked_masks(monkeypatch):
    from timeweave import video

    class DemoTracker:
        def __init__(self, image_size):
            assert image_size == 512

        def track(self, frames, seed_at):
            for time, frame in frames:
                yield time, frame, seed_at(time, frame)

    monkeypatch.setattr(video, "SamTracker", DemoTracker)
    response = request("POST", "/api/demo", data={"output_mode": "activation", "extraction_model": "sam_fast"})
    assert response.status_code == 200, response.text
    result = response.json()
    try:
        details = result["inspection"]["frames"]
        assert result["extraction_model"] == "sam_fast"
        assert result["sam_resolution"] == 512
        assert result["sam_matte_frames"] == sum(d["mask"] == "SAM 2.1 Tiny tracked subject" for d in details)
        assert result["sam_matte_frames"] >= 2
        assert any(d["saved"] and d["mask"] == "SAM 2.1 Tiny tracked subject" for d in details)
        assert result["peak_visible_afterimages"] > 0
        start, end = result["activation_window"]
        collapse_start = end - min(.8, (end - start) / 4)
        returning = [d for i, d in enumerate(details) if collapse_start <= i / result["fps"] < end]
        assert any(d["echoes"] for d in returning)
        assert not any(d["saved"] for d in returning)
    finally:
        request("DELETE", "/api/results/" + result["job_id"])


def test_sam_missing_checkpoint_reports_setup(monkeypatch, tmp_path):
    monkeypatch.setenv("TIMEWEAVE_SAM_CHECKPOINT", str(tmp_path / "missing.pt"))
    response = request("POST", "/api/demo", data={"output_mode": "video", "extraction_model": "sam"})
    assert response.status_code == 422
    assert "checkpoint is missing" in response.json()["detail"]
