"""Verify slowed-world exits and pose filtering using actual decoded MP4s.

No SAM checkpoint is needed: the test scene supplies known masks, so tests
measure the compositor independently of the tracker.
"""
import cv2
import numpy as np
import pytest

from tests.test_selected_world import scene
from timeweave.independent import (
    catch_up_world_time,
    distinct_from_recent,
    render_selected_from_arrays,
    world_mix,
    world_time,
)


def _decode(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            frames.append(image)
    finally:
        cap.release()
    return frames


def _puncher_x(frame):
    # The test's other person is a saturated red rectangle.
    red = (frame[:, :, 2] > 150) & (frame[:, :, 2] > frame[:, :, 1] * 1.7) & (frame[:, :, 0] < 100)
    yy, xx = np.nonzero(red)
    assert xx.size > 40, f'Expected to see puncher, got {xx.size} red pixels'
    return float(np.median(xx))


def test_highlight_keeps_slow_world_through_final_frame(tmp_path, monkeypatch):
    import timeweave.independent as independent
    frames, masks, _ = scene()
    # No image grading or ghosts: measure the actual red opponent position.
    monkeypatch.setattr(independent, 'lime_mint_grade', lambda frame, alpha, amount, style: frame.astype(np.float32))
    monkeypatch.setattr(independent, 'paint_textured_pose', lambda *args, **kwargs: None)
    path = tmp_path / 'highlight.mp4'
    info = render_selected_from_arrays(frames, masks, path, 10, start=.3, end=2.9,
        world_speed=.2, count=8, clip_mode='highlight')
    decoded = _decode(path)
    assert len(decoded) == len(frames)
    assert info['world_exit_style'] == 'hold'
    assert info['world_speed_applied'] == pytest.approx(.2)
    assert info['ghost_limit'] == 8
    # Selected actor is at the *live* final-frame position.
    original_x = 6 + 29 * 2 + 7
    np.testing.assert_allclose(decoded[-1][40, original_x], frames[-1][40, original_x], atol=20)
    # But the opponent is sampled from its earlier, slowed time; no late jump.
    source_world_idx = round(world_time(2.9, .3, 2.9, .2) * 10)
    assert abs(_puncher_x(decoded[-1]) - _puncher_x(frames[source_world_idx])) < 3
    assert abs(_puncher_x(decoded[-1]) - _puncher_x(frames[-1])) > 5
    assert world_mix(2.9, .3, 2.9, 'hold') == pytest.approx(1.0)


def test_full_video_catches_world_up_without_a_flash_or_position_jump(tmp_path, monkeypatch):
    import timeweave.independent as independent
    frames, masks, _ = scene()
    monkeypatch.setattr(independent, 'lime_mint_grade',
                        lambda frame, alpha, amount, style: frame.astype(np.float32))
    monkeypatch.setattr(independent, 'paint_textured_pose', lambda *args, **kwargs: None)
    path = tmp_path / 'full.mp4'
    info = render_selected_from_arrays(frames, masks, path, 10, count=8,
        start=.3, end=2.7, world_speed=.2, clip_mode='full')
    decoded = _decode(path)
    assert info['world_exit_style'] == 'catch_up'
    assert info['world_speed_applied'] == pytest.approx(.2)
    assert len(decoded) == 30
    # The original white overlay covered frames 26..28 with mean >211.
    # The puncher follows the accelerated source clock through the tail,
    # then reaches source time at the last frame instead of jumping at effect end.
    for idx in (26, 27, 28):
        assert decoded[idx].mean() < 170, (idx, decoded[idx].mean())
    assert decoded[23].mean() < 160
    for idx in (27, 28, 29):
        source_time = catch_up_world_time(idx / 10, .3, 2.7, 2.7, .2, 2.9)
        source_idx = min(len(frames) - 1, round(source_time * 10))
        assert abs(_puncher_x(decoded[idx]) - _puncher_x(frames[source_idx])) < 4
    assert abs(_puncher_x(decoded[29]) - _puncher_x(frames[-1])) < 3
    assert world_mix(2.6, .3, 2.7, 'catch_up', recovery_end=2.9) == pytest.approx(1.0)
    assert world_mix(2.7, .3, 2.7, 'catch_up', recovery_end=2.9) == pytest.approx(1.0)
    assert world_mix(2.9, .3, 2.7, 'catch_up', recovery_end=2.9) == pytest.approx(0.0)


def test_world_clock_accelerates_smoothly_and_rejoins_actor_time():
    start, end, source_end, speed, recovery_end = .3, 2.7, 2.7, .2, 2.9
    epsilon = 1e-4
    at_end = catch_up_world_time(end, start, end, source_end, speed, recovery_end)
    at_recovery = catch_up_world_time(recovery_end, start, end, source_end, speed, recovery_end)
    start_rate = (catch_up_world_time(end + epsilon, start, end, source_end, speed, recovery_end)
                  - at_end) / epsilon
    end_rate = (at_recovery - catch_up_world_time(
        recovery_end - epsilon, start, end, source_end, speed, recovery_end)) / epsilon
    assert at_end == pytest.approx(start + (end - start) * speed)
    assert at_recovery == pytest.approx(source_end + recovery_end - end)
    assert start_rate == pytest.approx(speed, abs=.01)
    assert end_rate == pytest.approx(1.0, abs=.01)


def test_duplicate_masks_rejected_and_moving_masks_kept():
    from types import SimpleNamespace
    prev = np.zeros((60,100), np.uint8)
    prev[10:50,20:50] = 255
    almost = np.zeros_like(prev)
    almost[10:50,22:52] = 255
    shifted = np.zeros_like(prev)
    shifted[10:50,38:68] = 255
    history = [SimpleNamespace(mask=prev)]
    assert not distinct_from_recent(almost, history)
    assert distinct_from_recent(shifted, history)
    assert distinct_from_recent(prev, [])
    assert not distinct_from_recent(np.zeros_like(prev), history)


def test_renderer_rejects_wrong_clip_mode(tmp_path):
    frames, masks, _ = scene(n=5)
    with pytest.raises(ValueError, match='Clip mode'):
        render_selected_from_arrays(frames, masks, tmp_path/'bad.mp4', 10, clip_mode='unknown')


def test_api_passes_clip_mode_to_independent_renderer(monkeypatch):
    import server
    from tests.test_api import request
    import json
    called = []
    def render(src, folder, **kwargs):
        called.append(kwargs)
        folder.mkdir(exist_ok=True, parents=True)
        (folder/'trail.mp4').write_bytes(b'VIDEO')
        return {'video':'trail.mp4','duration':1.,'inspection':None}
    monkeypatch.setattr(server,'process_selected_activation',render)
    payload={'output_mode':'activation','world_mode':'independent',
             'extraction_model':'sam_fast','subject_points':json.dumps([{'x':.6,'y':.5,'label':1}]),
             'clip_mode':'highlight'}
    response=request('POST','/api/process',data=payload,
        files={'file':('demo.mp4', (server.ROOT/'assets'/'demo_runner.mp4').read_bytes())})
    assert response.status_code==200, response.text
    assert called[0]['clip_mode']=='highlight'
    request('DELETE',f"/api/results/{response.json()['job_id']}")
