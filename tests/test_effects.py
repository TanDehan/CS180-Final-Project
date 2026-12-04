"""Regression tests for the two video effects and fixed digital zoom."""
import cv2
import numpy as np

from timeweave.effects import FixedZoom, SpeedStreak, crop_frame, lime_mint_grade
from timeweave.echo import EchoTrail
from timeweave.video import paint_textured_pose


def test_lime_background_keeps_original_live_subject_colors_and_texture():
    # The actor's bright skin and colored clothes must stay EXACTLY as in
    # the source, even when the background is independently graded to lime.
    frame = np.full((90, 120, 3), 215, np.uint8)
    frame[:, ::5] = 190  # subtle texture in both regions
    frame[12:78, 65:112] = (45, 80, 235)  # warm colored outfit, OpenCV BGR
    frame[18:38, 75:96] = (125, 180, 220)  # bright skin-tone patch
    frame[24:31, 80:93] = (20, 40, 65)  # dark facial details
    matte = np.zeros((90, 120), np.uint8)
    matte[12:78, 65:112] = 255
    np.testing.assert_allclose(lime_mint_grade(frame, matte, 0), frame)
    graded = lime_mint_grade(frame, matte, 1).astype(np.uint8)
    scenery = graded[40, 24].astype(int)
    assert scenery[1] > scenery[0] and scenery[1] > scenery[2]  # lime in BGR
    for y,x in ((40, 90), (22, 81), (27, 84)):
        np.testing.assert_allclose(graded[y,x], frame[y,x], atol=1)
    assert np.linalg.norm(graded[40,24].astype(float)-frame[40,24]) > 40
    half = lime_mint_grade(frame, matte, 0.5)
    assert np.mean(abs(half - frame)) < np.mean(abs(graded.astype(np.float32) - frame))


def test_live_subject_restored_in_original_colors_over_colored_afterimages():
    from timeweave.continuity import PendingFrame

    frame = np.full((70, 120, 3), 190, np.uint8)
    frame[20:60, 45:85] = (30, 95, 230)  # red shirt, BGR
    frame[25:35, 55:70] = (130, 180, 215)  # face
    mask = np.zeros(frame.shape[:2], np.uint8)
    mask[20:60, 45:85] = 255
    graded = lime_mint_grade(frame, mask, 1)
    # Pretend an old cyan afterimage crosses the active subject.
    echo = np.zeros_like(graded)
    echo[20:60, 30:100] = (225, 220, 60)
    composed = graded.copy()
    composed[20:60, 30:100] = 0.8 * echo[20:60, 30:100] + 0.2 * composed[20:60, 30:100]
    pending = PendingFrame(frame, frame, mask, mask, mask, None, echo,
                           composed, {}, live_frame=frame)
    class Writer:
        def send(self, output):
            self.output = output
    class Stages:
        def write(self, *args):
            pass
    writer = Writer()
    pending.write(writer, Stages(), None)
    np.testing.assert_array_equal(writer.output[28, 62], frame[28, 62])
    np.testing.assert_array_equal(writer.output[45, 62], frame[45, 62])
    # The trail remains colored outside the subject's outline.
    assert np.linalg.norm(writer.output[40, 36].astype(float) - frame[40, 36]) > 25


def test_fixed_zoom_is_centered_and_does_not_follow_subject():
    camera = FixedZoom(320, 180, zoom=1.12)
    A = camera.matrix()
    # Even when the person moves, there is no mask input and no tracking state.
    B = camera.matrix()
    np.testing.assert_array_equal(A, B)
    center = A @ np.array([160., 90., 1.])
    np.testing.assert_allclose(center, [160, 90], atol=1e-5)
    assert np.isclose(A[0, 0], 1.12)
    # A known off-center subject stays off-center; the camera does NOT pan.
    off_center = A @ np.array([255., 90., 1.])
    assert off_center[0] > 250


def test_fixed_digital_zoom_uses_real_pixels_no_repeated_border():
    h, w = 180, 320
    frame = np.zeros((h, w, 3), np.uint8)
    frame[:, :, 0] = np.arange(w, dtype=np.uint16)[None, :] % 256
    frame[:, :, 1] = np.arange(h, dtype=np.uint8)[:, None]
    frame[:, :, 2] = 128
    matrix = FixedZoom(w, h, zoom=1.12).matrix()
    zoom = float(matrix[0, 0])
    left = (0 - float(matrix[0, 2])) / zoom
    right = (w - float(matrix[0, 2])) / zoom
    top = (0 - float(matrix[1, 2])) / zoom
    bottom = (h - float(matrix[1, 2])) / zoom
    assert -1e-4 <= left < right <= w + 1e-4
    assert -1e-4 <= top < bottom <= h + 1e-4
    output = crop_frame(frame, matrix)
    assert output.shape == frame.shape
    assert len(np.unique(output[90, :30, 0])) > 15
    assert len(np.unique(output[90, -30:, 0])) > 15
    assert np.ptp(output[:, 160, 1]) > 100


def test_fixed_zoom_one_is_identity_and_rejects_zoom_out():
    import pytest
    frame = np.arange(90 * 160 * 3, dtype=np.uint32).reshape(90, 160, 3).astype(np.uint8)
    np.testing.assert_array_equal(crop_frame(frame, FixedZoom(160, 90, 1.0).matrix()), frame)
    with pytest.raises(ValueError, match='at least 1x'):
        FixedZoom(320, 180, zoom=0.95)


def test_persistent_echo_retains_old_captures_and_adds_multiple_poses():
    trail = EchoTrail(4, persistent=True, min_interval=0.2)
    pose = np.eye(3)
    for i in range(15):
        mask = np.zeros((90, 400), np.uint8)
        mask[20:70, 3 + i*22:23 + i*22] = 255
        source = np.zeros((90, 400, 3), np.uint8)
        source[mask>0] = (80, 130, 210)
        trail.advance(source, mask, pose, i * 0.28)
    assert trail.serial > 4
    current = np.zeros((90, 400), np.uint8)
    visible = trail.visible(current, pose, 4.21)
    assert len(visible) > 4  # count is a sensitivity setting, not a lifetime cap
    assert visible[-1][0].serial == 0  # oldest pose still present >2.8 s later
    assert trail.history[0].frame.ndim == 3


def test_pose_replay_keeps_photo_texture():
    source = np.full((50, 65, 3), (35, 60, 195), np.uint8)
    source[12:36, 20:35] = (190, 75, 40)  # a different clothing color
    mask = np.zeros((50,65), np.uint8)
    mask[7:42, 10:48] = 255
    output = np.zeros_like(source, dtype=np.float32)
    paint_textured_pose(output, source, np.eye(2,3), mask, .4, .85)
    assert np.max(output[20, 25]) > 0
    assert np.linalg.norm(output[20, 25] - output[20, 15]) > 30
    assert not output[2,2].any()


def test_superspeed_streak_is_diffuse_colored_and_collapses():
    trail = SpeedStreak(max_age=1.1)
    frame = np.full((120, 260, 3), 45, np.uint8)
    for i in range(14):
        mask = np.zeros((120, 260), np.uint8)
        x = 25 + 11*i
        mask[25:94, x:x+19] = 255
        source = frame.copy()
        source[mask > 0] = (30, 80, 230)  # bright reddish subject, BGR
        trail.advance(source, mask, np.eye(3), i / 20)
    ribbon, alpha, collapse = trail.render(frame.shape, np.eye(3), .66, 1.8)
    assert alpha.max() > .04 and np.count_nonzero(alpha > .015) > 150
    assert ribbon[alpha > .06,2].mean() > ribbon[alpha > .06,0].mean()
    assert collapse == 0
    _, shrunk, collapsed = trail.render(frame.shape, np.eye(3), 1.79, 1.8)
    assert collapsed > .9
    assert shrunk.max() < alpha.max() * .08


def test_superspeed_streak_begins_with_first_punch_when_torso_stays_put():
    from timeweave.effects import SpeedStreak
    streak = SpeedStreak()
    h, w = 110, 190
    frame = np.full((h, w, 3), (120, 135, 150), np.uint8)
    pose = np.eye(3)
    def body(arm_height):
        mask = np.zeros((h, w), np.uint8)
        mask[22:93, 65:92] = 255
        cv2.rectangle(mask, (90,arm_height), (144,arm_height+8), 255, -1)
        return mask
    before = body(40)
    after = body(58)  # distinct punching pose, same stationary torso
    streak.advance(frame, before, pose, 0.0)
    original, first_alpha, _ = streak.render(frame.shape, pose, 0.0, 2.0)
    assert np.count_nonzero(first_alpha) == 0  # no history yet
    streak.advance(frame, after, pose, 0.04)
    assert streak.limb_segments  # already triggered at the FIRST pose change
    _, visible, collapsed = streak.render(frame.shape, pose, 0.04, 2.0)
    assert collapsed == 0
    assert np.count_nonzero(visible > 0.015) > 50


def test_early_streak_survives_person_confirmation_for_same_actor():
    from timeweave.effects import SpeedStreak
    streak=SpeedStreak()
    scene=np.full((90,160,3), 120, np.uint8)
    early=np.zeros((90,160),np.uint8)
    early[20:70,40:60]=255
    streak.advance(scene,early,np.eye(3),0.0)
    person=early.copy()
    person[28:60,57:67]=255  # newly detected extended arm
    assert streak.belongs_to(person,np.eye(3))
    unrelated=np.zeros_like(early)
    unrelated[20:70,115:135]=255
    assert not streak.belongs_to(unrelated,np.eye(3))
