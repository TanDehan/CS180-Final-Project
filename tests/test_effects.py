"""Regression tests for the two separate video effects and follow-camera."""
import cv2
import numpy as np

from timeweave.effects import FollowCamera, SpeedStreak, lime_mint_grade
from timeweave.echo import EchoTrail
from timeweave.video import paint_textured_pose


def test_lime_background_mint_live_subject_at_equal_input_brightness():
    # Both areas begin with equal brightness; the mask alone must give the
    # subject a mint/aqua identity and the background a bright lime identity.
    frame = np.full((90, 120, 3), 215, np.uint8)
    frame[:, ::5] = 190  # retain subtle texture in both regions
    matte = np.zeros((90, 120), np.uint8)
    matte[12:78, 65:112] = 255
    original = lime_mint_grade(frame, matte, 0)
    np.testing.assert_allclose(original, frame)
    graded = lime_mint_grade(frame, matte, 1).astype(np.uint8)
    scenery = graded[40, 24].astype(int)
    person = graded[40, 94].astype(int)
    assert scenery[1] > scenery[0] and scenery[1] > scenery[2]  # lime BGR
    assert person[0] > scenery[0] + 30    # mint has stronger blue/cyan
    assert person[1] > 130 and person[0] > 100
    assert np.linalg.norm(graded[40, 94].astype(float)-graded[40, 95]) > 10
    half = lime_mint_grade(frame, matte, 0.5)
    assert np.mean(abs(half - frame)) < np.mean(abs(graded.astype(np.float32) - frame))


def test_follow_camera_centers_subject_even_at_edge():
    follow = FollowCamera(320, 180, zoom=1.12)
    matte = np.zeros((180, 320), np.uint8)
    matte[65:125, 55:85] = 255
    A = follow.matrix(matte)
    center = A @ np.array([69.5, 94.5, 1])
    np.testing.assert_allclose(center, [160, 90], atol=2)
    next_matte = np.zeros_like(matte)
    next_matte[65:125, 185:215] = 255
    B = follow.matrix(next_matte)
    assert A[0, 2] > B[0, 2]  # camera pans with actor
    assert np.isclose(A[0, 0], 1.12) and np.isclose(B[0, 0], 1.12)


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
