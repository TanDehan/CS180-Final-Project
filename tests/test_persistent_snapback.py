"""Snapshot persistence and farthest-first collapse for independent-world activation.

These tests use known masks and real encoded MP4 output, not a SAM model.
"""
from pathlib import Path

import cv2
import numpy as np

from timeweave.echo import EchoTrail
from timeweave.independent import render_selected_from_arrays
from tests.test_selected_world import scene


def _rect_at(x, *, width=220):
    mask = np.zeros((72, width), np.uint8)
    mask[16:61, x:x + 17] = 255
    return mask


def test_snap_back_starts_with_spatially_farthest_ghost_and_ends_nearest():
    trail = EchoTrail(12, persistent=True)
    # Capture order is intentionally NOT spatial order; farthest ghost is 1.
    for i, x in enumerate((55, 10, 116)):
        mask = _rect_at(x)
        trail.advance(np.repeat(mask[:, :, None], 3, axis=2), mask, np.eye(3), i * .45)
    live = _rect_at(182)
    target = (190., 38.)
    before = {e.serial: warp for e, warp, *_ in trail.visible(
        live, np.eye(3), 2., 0., 'converge', collapse_target=target)}
    early = {e.serial: warp for e, warp, *_ in trail.visible(
        live, np.eye(3), 2., .14, 'converge', collapse_target=target)}
    assert set(before) == set(early) == {0, 1, 2}
    assert not np.allclose(early[1], before[1])  # farthest departs first
    np.testing.assert_allclose(early[0], before[0])
    np.testing.assert_allclose(early[2], before[2])
    middle = {e.serial: warp for e, warp, *_ in trail.visible(
        live, np.eye(3), 2., .52, 'converge', collapse_target=target)}
    assert 1 not in middle and 0 in middle and 2 in middle
    assert not np.allclose(middle[0], before[0])
    np.testing.assert_allclose(middle[2], before[2])
    last = {e.serial: warp for e, warp, *_ in trail.visible(
        live, np.eye(3), 2., .83, 'converge', collapse_target=target)}
    assert set(last) == {2}
    assert not np.allclose(last[2], before[2])
    assert not trail.visible(live, np.eye(3), 2., 1., 'converge', collapse_target=target)


def test_snapback_frozen_target_does_not_follow_current_actor():
    trail = EchoTrail(6, persistent=True)
    mask = _rect_at(15)
    trail.advance(np.repeat(mask[:, :, None], 3, axis=2), mask, np.eye(3), 0.)
    out_a = trail.visible(_rect_at(130), np.eye(3), 1.0, .5, 'converge', collapse_target=(190, 38))
    out_b = trail.visible(_rect_at(205), np.eye(3), 1.0, .5, 'converge', collapse_target=(190, 38))
    assert out_a and out_b
    np.testing.assert_allclose(out_a[0][1], out_b[0][1])


def test_snapback_eases_out_of_the_captured_pose_without_an_initial_lurch():
    trail = EchoTrail(1, persistent=True)
    mask = _rect_at(15)
    trail.advance(np.repeat(mask[:, :, None], 3, axis=2), mask, np.eye(3), 0.)
    target = (190., 38.)

    def center_at(progress):
        visible = trail.visible(mask, np.eye(3), 1., progress, 'converge',
                                collapse_target=target)
        assert visible
        warp = visible[0][1]
        return warp[:2, :2] @ np.array([23., 38.]) + warp[:, 2]

    origin = np.array([23., 38.])
    early = np.linalg.norm(center_at(.1) - origin)
    later = np.linalg.norm(center_at(.2) - origin)
    assert 0 < early < later * .3


def test_first_ghost_survives_capture_cap_and_idle_time_until_snapback(tmp_path):
    frames, masks, _ = scene(n=64)
    # Enough time/movement to fill a 3-ghost limit early in the effect.
    info = render_selected_from_arrays(
        frames, masks, tmp_path/'output.mp4', 12,
        count=3, start=.25, end=4.95, clip_mode='highlight',
        world_speed=.1, world_interpolation='nearest',
        ending_mode='converge', stages_path=tmp_path/'stages.mp4')
    assert info['ghost_limit'] == 3
    assert info['peak_visible_afterimages'] == 3
    assert info['held_ghosts_through_buildup']
    assert info['collapse_order'] == 'farthest_first'
    assert info['world_speed_applied'] == .1
    frames_info = info['inspection']['frames']
    assert any(0 in detail['echoes'] for detail in frames_info if detail['echoes'])
    # After all three slots have been filled, first ghost remains near the end
    # of accumulation instead of being ejected or faded during idle frames.
    collapse_start = 4.95 - min(.8 * (4.95 - .25), max(.45, .16 * 3))
    last_buildup = min(len(frames_info)-1, int((collapse_start - .07) * 12))
    assert 0 in frames_info[last_buildup]['echoes'], frames_info[last_buildup]
    assert max(len(d['echoes']) for d in frames_info) == 3
    assert Path(tmp_path/'output.mp4').stat().st_size > 1000
    cap = cv2.VideoCapture(str(tmp_path/'output.mp4'))
    assert cap.read()[0]
    cap.release()


def test_anime_ending_still_available_without_snapback():
    trail = EchoTrail(3, persistent=True)
    mask = _rect_at(8)
    trail.advance(np.repeat(mask[:, :, None], 3, axis=2), mask, np.eye(3), 0.)
    hold = trail.visible(_rect_at(150), np.eye(3), 1, .12, 'anime')
    assert hold
    np.testing.assert_allclose(hold[0][1], np.eye(3)[:2])
