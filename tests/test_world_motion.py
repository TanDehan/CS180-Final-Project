"""Focused tests for CPU world-time interpolation, pose diversity and action ending.

No checkpoint required: decoded MP4 and controlled masks isolate rendering logic.
"""
import cv2
import numpy as np
import pytest

from tests.test_selected_world import scene
from timeweave.independent import (
    distinct_from_recent, interpolate_world_pair, render_selected_from_arrays,
    suggest_action_end, world_flow_fields,
)


def _masks_with_motion_and_settle(n=64, last_active=35, pause=None, dropped_tail=False):
    masks = []
    x = 8
    for i in range(n):
        if 5 < i <= last_active and not (pause and pause[0] <= i < pause[1]):
            x += 2
        mask = np.zeros((96, 200), np.uint8)
        mask[20:76, x:x+17] = 255
        if dropped_tail and i > last_active + 2:
            mask[:] = 0
        masks.append(mask)
    return masks


def test_actor_end_detects_last_burst_not_first_pause():
    masks = _masks_with_motion_and_settle(last_active=43, pause=(19, 29))
    detected = suggest_action_end(masks, 12, start=.4)
    assert detected is not None
    assert 3.9 < detected < 4.8, detected


def test_actor_end_does_not_truncate_motion_at_source_boundary():
    masks = _masks_with_motion_and_settle(last_active=62)
    assert suggest_action_end(masks, 12, start=.4) is None


def test_actor_end_never_uses_lost_tracking_as_stillness():
    masks = _masks_with_motion_and_settle(last_active=32, dropped_tail=True)
    assert suggest_action_end(masks, 12, start=.4) is None


def test_no_false_end_when_subject_is_always_still():
    masks = _masks_with_motion_and_settle(last_active=0)
    assert suggest_action_end(masks, 12, start=.4) is None


def test_world_interpolation_exact_endpoints_and_fallback():
    rng = np.random.default_rng(9)
    a = rng.integers(0, 255, (80, 130, 3), dtype=np.uint8)
    b = np.roll(a, 2, axis=1)
    np.testing.assert_array_equal(interpolate_world_pair(a, b, 0), a)
    np.testing.assert_array_equal(interpolate_world_pair(a, b, 1), b)
    np.testing.assert_array_equal(interpolate_world_pair(a, b, .4, method='nearest'), a)
    np.testing.assert_array_equal(interpolate_world_pair(a, b, .6, method='nearest'), b)
    forward, backward = world_flow_fields(a, b)
    assert forward.shape == backward.shape == (80, 130, 2)
    mixed = interpolate_world_pair(a, b, .4, flow_fields=(forward, backward))
    assert mixed.dtype == np.uint8 and mixed.shape == a.shape
    with pytest.raises(ValueError, match='interpolation'):
        interpolate_world_pair(a, b, .5, method='unknown')


def test_uncertain_world_interpolation_has_no_halfway_frame_snap():
    earlier = np.zeros((40, 64, 3), dtype=np.uint8)
    later = np.full_like(earlier, 200)
    forward = np.zeros((40, 64, 2), dtype=np.float32)
    backward = np.full_like(forward, 50.)

    before = interpolate_world_pair(earlier, later, .49,
                                   flow_fields=(forward, backward))
    after = interpolate_world_pair(earlier, later, .51,
                                  flow_fields=(forward, backward))
    assert np.abs(float(before.mean()) - float(after.mean())) <= 5


def test_pose_filter_looks_at_all_visible_ghosts_not_just_last_two():
    from types import SimpleNamespace
    masks = []
    for left in [10, 35, 65]:
        mask = np.zeros((60, 120), np.uint8)
        mask[8:45, left:left+20] = 255
        masks.append(SimpleNamespace(mask=mask))
    assert not distinct_from_recent(masks[0].mask, masks)
    new = np.zeros((60, 120), np.uint8)
    new[8:45, 90:110] = 255
    assert distinct_from_recent(new, masks)


def test_highlight_action_end_trims_stable_tail_without_affecting_world_speed(tmp_path):
    frames, masks, wall = scene(n=64)
    # Stop the selected actor at frame 37. Keep punching opponent's source
    # motion independent to verify world still slows even while actor settles.
    for i in range(38, len(frames)):
        x_last = 6 + 37*2
        last_img = frames[37]
        actor_pixels = masks[37] > 0
        masks[i] = masks[37].copy()
        # Replace only synthetic actor, not the other person.
        frames[i][actor_pixels] = last_img[actor_pixels]
    end = suggest_action_end(masks, 12, start=.4)
    assert end is not None, end
    info = render_selected_from_arrays(frames, masks, tmp_path/'settled.mp4', 12,
                                       start=.4, world_speed=.2, clip_mode='highlight',
                                       world_interpolation='flow')
    assert info['action_end_detected']
    assert info['frames'] < len(frames)
    assert info['world_speed_applied'] == .2
    assert info['ghost_limit'] == 8
    cap = cv2.VideoCapture(str(tmp_path/'settled.mp4'))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == info['frames']
    cap.release()


def test_control_validation_reaches_server(monkeypatch):
    import server
    from tests.test_api import request
    import json
    called = []
    def fake(*args, **kwargs):
        called.append(kwargs)
        folder = args[1]
        folder.mkdir(exist_ok=True, parents=True)
        (folder/'trail.mp4').write_bytes(b'FAKE')
        return {'video':'trail.mp4','duration':1.,'inspection':None}
    monkeypatch.setattr(server,'process_selected_activation',fake)
    payload = {'output_mode':'activation','world_mode':'independent','extraction_model':'sam_fast',
               'subject_points':json.dumps([{'x':.7,'y':.4,'label':1}]),
               'world_interpolation':'nearest', 'actor_speed':'1.35','world_speed':'0.37'}
    source = (server.ROOT/'assets'/'demo_runner.mp4').read_bytes()
    r = request('POST','/api/process',data=payload,
                files={'file':('demo.mp4', source)})
    assert r.status_code==200, r.text
    assert called[0]['world_interpolation']=='nearest'
    assert called[0]['actor_speed']==1.35 and called[0]['world_speed']==.37
    request('DELETE',f"/api/results/{r.json()['job_id']}")
    for rate in ('0', '4.1', 'nan'):
        r = request('POST','/api/process',data={**payload,'actor_speed':rate},
                    files={'file':('demo.mp4', source)})
        assert r.status_code==400
    payload['world_interpolation']='invalid'
    r = request('POST','/api/process',data=payload,
                files={'file':('demo.mp4', source)})
    assert r.status_code==400
    html = (server.WEB/'video.html').read_text()
    js = (server.WEB/'video.js').read_text()
    assert 'id="worldInterpolation"' in html
    assert "form.set('world_interpolation', get('worldInterpolation').value)" in js


@pytest.mark.parametrize('actor,world,frames_expected,actor_idx,world_idx', [
    (.5, .1, 50, 8, 6), (2., .5, 20, 17, 8), (2., 1., 20, 17, 11),
    (.5, .5, 50, 8, 8), (1.25, 0, 26, 12, 5),
])
def test_custom_speeds_use_output_seconds(tmp_path, actor, world, frames_expected, actor_idx, world_idx):
    frames, masks, _ = scene(n=30)
    path = tmp_path / 'render.mp4'
    info = render_selected_from_arrays(frames, masks, path, 10, start=.5, end=2.5,
        actor_speed=actor, world_speed=world, stages_path=tmp_path/'stages.mp4',
        world_interpolation='nearest')
    assert info['frames'] == frames_expected
    assert info['world_speed_applied'] == world
    timeline = info['inspection']['frames']
    assert (timeline[11]['actor_frame'], timeline[11]['world_frame']) == (actor_idx, world_idx)
    assert timeline[-1]['actor_frame'] == timeline[-1]['world_frame'] == 29
    video = cv2.VideoCapture(str(path))
    try:
        assert int(video.get(cv2.CAP_PROP_FRAME_COUNT)) == frames_expected
        video.set(cv2.CAP_PROP_POS_FRAMES, 11)
        ok, image = video.read()
        assert ok
        # A patch inside the actor's shirt must come from its chosen source frame.
        cx = 6 + 2 * actor_idx + 7
        np.testing.assert_allclose(image[35:40,cx-2:cx+3].mean(axis=(0,1)),
                                   frames[actor_idx][37,cx], atol=12)
    finally:
        video.release()


def test_real_sam_entrypoint_keeps_auto_highlight_end_unset(monkeypatch, tmp_path):
    """Guard against the API path pre-filling `end` and bypassing detection."""
    from timeweave import independent
    from types import SimpleNamespace
    frames = [np.zeros((48, 80, 3), np.uint8) for _ in range(30)]
    masks = []
    for i in range(30):
        mask = np.zeros((48, 80), np.uint8)
        mask[8:40, 10 + min(i, 15):28 + min(i, 15)] = 255
        masks.append(mask)
    monkeypatch.setattr(independent, 'read_clip', lambda source, quick: (frames, [i/12 for i in range(30)], 12.0))
    class FakeTracker:
        def __init__(self, resolution): pass
        def track(self, decoded, seed_at):
            for i, (t, frame) in enumerate(decoded):
                yield t, frame, masks[i]
    monkeypatch.setattr(independent, 'SamTracker', FakeTracker)
    captured = {}
    class ExitAfterCapture(Exception): pass
    def capture(frames, masks, output, fps, **kwargs):
        captured.update(kwargs)
        raise ExitAfterCapture
    monkeypatch.setattr(independent, 'render_selected_from_arrays', capture)
    with pytest.raises(ExitAfterCapture):
        independent.process_selected_activation('source.mp4', tmp_path/'out',
            points=[{'x': .3, 'y': .4, 'label': 1}], clip_mode='highlight',
            extraction_model='sam_fast')
    assert captured['end'] is None
    assert captured['clip_mode'] == 'highlight'


def test_new_default_world_speed_is_ten_times_slower_and_pose_limit_twelve(tmp_path):
    from tests.test_selected_world import scene
    frames, masks, _ = scene(n=35)
    info = render_selected_from_arrays(
        frames, masks, tmp_path / 'world_point_one.mp4', 10,
        start=.3, end=3.2, count=12, clip_mode='highlight',
        world_interpolation='nearest')
    assert info['world_speed_applied'] == pytest.approx(.1)
    assert info['ghost_limit'] == 12
    assert info['frames'] == 35
