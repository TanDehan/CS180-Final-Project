"""Regression tests for the independently retimed, movement-driven ghost cap."""
from pathlib import Path
import cv2
import numpy as np

from timeweave.echo import EchoTrail
from timeweave.independent import render_selected_from_arrays
from tests.test_selected_world import scene


def _mask(x):
    result = np.zeros((72, 360), np.uint8)
    result[12:58, x:x+18] = 255
    return result


def _captures(maximum, positions):
    trail = EchoTrail(maximum, persistent=True, min_interval=.08)
    for i, x in enumerate(positions):
        mask = _mask(x)
        trail.advance(np.repeat(mask[:, :, None], 3, axis=2), mask,
                      np.eye(3), i * .12)
    return [echo.time for echo in trail.history]


def test_higher_cap_does_not_reduce_motion_threshold():
    # Candidate snapshots are identical for either cap: the limit must NOT
    # lower the motion threshold and capture shallow shape jitter.
    positions = [20, 20, 21, 20, 21, 20, 21, 20, 25, 31, 37, 43, 49, 55]
    assert _captures(8, positions) == _captures(24, positions)
    # Stationary actor cannot fill twenty-four slots just because they are allowed.
    assert len(_captures(24, [20] * 32)) == 1


def test_renderer_allows_24_but_default_is_8(tmp_path):
    frames, masks, _ = scene(n=36, w=190)
    default = render_selected_from_arrays(frames, masks, tmp_path/'default.mp4', 10,
        start=.3, end=3.2, world_speed=.1, world_interpolation='nearest')
    raised = render_selected_from_arrays(frames, masks, tmp_path/'raised.mp4', 10,
        count=24, start=.3, end=3.2, world_speed=.1, world_interpolation='nearest')
    assert default['ghost_limit'] == 8
    assert raised['ghost_limit'] == 24
    assert raised['peak_visible_afterimages'] <= 24
    assert raised['peak_visible_afterimages'] > 0
    assert raised['world_speed_applied'] == default['world_speed_applied'] == .1
    assert raised['duration'] == default['duration']
    # Actual encoded video exists and keeps the requested time base.
    cap = cv2.VideoCapture(str(tmp_path/'raised.mp4'))
    assert cap.isOpened()
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == raised['frames']
    cap.release()


def test_ui_and_server_agree_on_maximum():
    root = Path(__file__).resolve().parents[1]
    html = (root/'web/video.html').read_text()
    assert 'id="count" min="2" max="24" value="8"' in html
    assert 'up to 24 distinct ghosts' in html
    js = (root/'web/subject-picker.js').read_text()
    assert "detail.max = independent() ? '24' : '12'" in js
    import server
    from tests.test_api import request
    import json
    from unittest.mock import patch
    params = {'output_mode':'activation', 'world_mode':'independent',
              'extraction_model':'sam_fast', 'moments':'24',
              'subject_points':json.dumps([{'x':.2,'y':.5,'label':1}])}
    with patch.object(server, 'process_selected_activation') as mock:
        def fake(_, directory, **kwargs):
            directory.mkdir(exist_ok=True, parents=True)
            (directory/'trail.mp4').write_bytes(b'FAKE')
            return {'video':'trail.mp4','duration':1.,'peak_visible_afterimages':0}
        mock.side_effect = fake
        response = request('POST','/api/process', data=params,
                files={'file':('clip.mp4',b'fake-video-data'*20)})
    assert response.status_code == 200, response.text
    assert mock.call_args.kwargs['count'] == 24
    request('DELETE', f"/api/results/{response.json()['job_id']}")
