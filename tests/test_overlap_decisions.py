"""End-to-end regression: close people are not equivalent to occluding people."""

import cv2
import numpy as np

import timeweave.independent as independent
from tests.test_selected_world import scene


class _NullWriter:
    def send(self, _):
        pass
    def close(self):
        pass


class _RecordStages:
    instances = []

    def __init__(self, *args):
        self.writer = _NullWriter()
        self.details = []
        self.instances.append(self)

    def write(self, *args, **kwargs):
        self.details.append(args[6])


def _run(tmp_path, monkeypatch, *, crossing=False):
    frames, masks, _ = scene(n=34)
    opponents = []
    for i in range(len(frames)):
        x = 6 + i * 2
        other = np.zeros_like(masks[i])
        # A near miss one pixel away from the actor's right boundary.
        other[30:43, x + 17:x + 29] = 255
        if crossing and i == 18:
            # One genuinely occluded torso region, not a close hand.
            masks[i][31:42, x + 8:x + 15] = 0
            other[31:42, x - 10:x + 15] = 255
        opponents.append(other)
    _RecordStages.instances.clear()
    monkeypatch.setattr(independent, 'StageRecorder', _RecordStages)
    output = tmp_path / ('crossing.mp4' if crossing else 'near.mp4')
    result = independent.render_selected_from_arrays(
        frames, masks, output, 10, count=16, start=.3, end=3.0,
        world_speed=.1, world_interpolation='nearest',
        occluder_masks=opponents, coverage_threshold=0.,
        stages_path=tmp_path / 'stages.mp4')
    return result, _RecordStages.instances[-1].details, output


def test_nearby_puncher_does_not_suppress_ghosts_or_skip_new_poses(tmp_path, monkeypatch):
    result, details, output = _run(tmp_path, monkeypatch)
    assert result['world_speed_applied'] == .1
    assert result['ghost_limit'] == 16
    assert result['peak_visible_afterimages'] > 0
    assert sum(d['source_contact_pixels'] for d in details) == 0
    assert sum(d['confirmed_missing_body_pixels'] for d in details) == 0
    assert not any(d['occluded_pose_skipped'] for d in details)
    assert output.stat().st_size > 1000
    cap = cv2.VideoCapture(str(output))
    try:
        assert cap.isOpened()
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == result['frames']
    finally:
        cap.release()


def test_genuine_occluding_arm_recovers_real_pixels_when_available(tmp_path, monkeypatch):
    result, details, _ = _run(tmp_path, monkeypatch, crossing=True)
    assert result['world_speed_applied'] == .1
    assert details[18]['confirmed_missing_body_pixels'] > 12
    # When donor pixels are restored, source-time ghost suppression is no
    # longer needed: the live actor layer itself protects those pixels.
    assert details[18]['live_recovered_pixels'] > 12
    assert details[18]['source_contact_pixels'] == 0
    assert not details[18]['occluded_pose_skipped']
    assert details[17]['source_contact_pixels'] == 0
    assert details[19]['source_contact_pixels'] == 0


def test_genuine_occlusion_without_recovery_is_locally_protected(tmp_path, monkeypatch):
    def cannot_recover(frames, frame, alpha, *args, **kwargs):
        return alpha.copy(), frame.astype(np.float32), np.zeros_like(alpha)
    monkeypatch.setattr(independent, 'recover_live_subject', cannot_recover)
    result, details, _ = _run(tmp_path, monkeypatch, crossing=True)
    assert result['world_speed_applied'] == .1
    assert details[18]['confirmed_missing_body_pixels'] > 12
    assert details[18]['live_recovered_pixels'] == 0
    assert details[18]['source_contact_pixels'] > 12
    assert details[18]['occluded_pose_skipped']
    # All unrelated source times remain eligible for capture.
    for i in (17, 19):
        assert details[i]['source_contact_pixels'] == 0
        assert not details[i]['occluded_pose_skipped']
    assert details[20]['echoes'], 'older ghosts remain visible after occlusion'
