"""Regression tests for the two separate video effects and follow-camera."""
import cv2
import numpy as np

from timeweave.effects import FollowCamera, SpeedStreak, lime_mint_grade
from timeweave.echo import EchoTrail
from timeweave.video import paint_textured_pose, in_activation_accumulation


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


def _assert_crop_inside_source(A, width, height):
    """Mapped output corners must sample pixels within the source image."""
    zoom = A[0, 0]
    left, right = (-A[0, 2] / zoom, (width - 1 - A[0, 2]) / zoom)
    top, bottom = (-A[1, 2] / zoom, (height - 1 - A[1, 2]) / zoom)
    # Pixel-center coordinates can extend a fraction beyond width-1 due to
    # interpolation; they must not leave the source image rectangle.
    assert -1e-4 <= left <= right <= width + 1e-4
    assert -1e-4 <= top <= bottom <= height + 1e-4


def test_follow_camera_bounds_crop_at_left_and_right_edges():
    for left in (5, 265):
        follow = FollowCamera(320, 180, zoom=1.12)
        matte = np.zeros((180, 320), np.uint8)
        matte[65:125, left:left+30] = 255
        A = follow.matrix(matte)
        _assert_crop_inside_source(A, 320, 180)
        # An actor too close to the image edge must NOT be perfectly centered:
        # doing so would require sampling beyond the source frame.
        x = left + 14.5
        assert abs((A @ np.array([x, 94.5, 1]))[0] - 160) > 10


def test_follow_camera_centers_when_possible_and_pans_with_actor():
    follow = FollowCamera(320, 180, zoom=1.12)
    matte = np.zeros((180, 320), np.uint8)
    matte[65:125, 145:175] = 255
    A = follow.matrix(matte)
    np.testing.assert_allclose(A @ [159.5, 94.5, 1], [160, 90], atol=2)
    next_matte = np.zeros_like(matte)
    next_matte[65:125, 245:275] = 255
    B = follow.matrix(next_matte)
    assert A[0, 2] > B[0, 2]  # camera pans right with actor
    assert np.isclose(A[0, 0], 1.12) and np.isclose(B[0, 0], 1.12)
    _assert_crop_inside_source(A, 320, 180)
    _assert_crop_inside_source(B, 320, 180)


def test_activation_captures_only_during_accumulation():
    start, end, collapse = 1.0, 5.0, 0.8
    for t in (0.0, 0.99, 4.2, 4.5, 5.0):
        assert not in_activation_accumulation(t, start, end, collapse)
    for t in (1.0, 1.5, 3.8, 4.199):
        assert in_activation_accumulation(t, start, end, collapse)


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


def test_collapsing_echo_tracks_live_actor_across_camera_motion():
    trail = EchoTrail(4, persistent=True)
    mask = np.zeros((80, 220), np.uint8)
    mask[20:60, 10:30] = 255
    trail.advance(mask, mask, np.eye(3), 0)
    camera = np.eye(3)
    camera[0, 2] = 12
    live = np.roll(mask, 120, axis=1)
    center = np.array([19.5, 39.5, 1])
    _, anchored, _, strength = trail.visible(live, camera, 1)[0]
    np.testing.assert_allclose(anchored @ center, [31.5, 39.5])
    _, midway, exposed, returning_strength = trail.visible(live, camera, 1.2, collapse=.5)[0]
    np.testing.assert_allclose(midway @ center, [58.5, 39.5])
    assert midway[0, 0] == anchored[0, 0]
    assert returning_strength == strength
    assert np.any(exposed) and not exposed[live > 0].any()

    # During a missed detection the last target stays in scene coordinates.
    camera[0, 2] += 8
    _, missed, _, _ = trail.visible(np.zeros_like(live), camera, 1.3, collapse=.5)[0]
    np.testing.assert_allclose(missed @ center, (midway @ center) + [8, 0])
    moved = np.roll(live, 22, axis=1)
    _, near, _, _ = trail.visible(moved, camera, 1.35, collapse=.85)[0]
    np.testing.assert_allclose(near @ center, [39.5 + .85**2 * (161.5 - 39.5), 39.5])
    assert 0 < near[0, 0] < midway[0, 0]
    assert not trail.visible(moved, camera, 1.4, collapse=1)


def test_ghosts_leave_in_capture_order_and_arrive_separately():
    trail = EchoTrail(8, persistent=True)
    base = np.zeros((60, 240), np.uint8)
    base[10:50, 5:15] = 255
    pose = np.eye(3)
    for i in range(3):
        mask = np.roll(base, 50*i, axis=1)
        trail.advance(mask, mask, pose, i*.4)
    live = np.roll(base, 190, axis=1)
    departing = {e.serial: warp for e, warp, *_ in trail.visible(live, pose, 2, .3)}
    assert departing[0][0, 2] > departing[1][0, 2] > departing[2][0, 2] == 0
    arriving = [e.serial for e, *_ in trail.visible(live, pose, 2.4, .8)]
    assert 0 not in arriving and 2 in arriving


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


def test_anime_ending_stays_world_anchored_and_fades_oldest_first():
    trail = EchoTrail(4, persistent=True)
    base = np.zeros((70, 260), np.uint8)
    base[16:55, 5:22] = 255
    pose = np.eye(3)
    for i in range(3):
        mask = np.roll(base, i * 65, axis=1)
        trail.advance(mask.copy(), mask, pose, 0.3 * i)
    live = np.zeros_like(base)
    live[16:55, 220:238] = 255
    camera = pose.copy()
    camera[0, 2] = 8
    # In the first part of release, all stored poses hold their world positions.
    early = trail.visible(live, camera, 1.4, collapse=.10, ending_mode='anime')
    assert {e.serial for e, *_ in early} == {0, 1, 2}
    for e, warp, _, _ in early:
        np.testing.assert_allclose(warp, (camera @ e.inverse_pose)[:2])
    # At halfway, the oldest has vanished, the newest remains; no pose travels.
    midway = trail.visible(live, camera, 1.7, collapse=.55, ending_mode='anime')
    assert {e.serial for e, *_ in midway} == {1, 2}
    gains = {e.serial: opacity for e, _, _, opacity in midway}
    assert gains[1] < gains[2]
    for e, warp, _, _ in midway:
        np.testing.assert_allclose(warp, (camera @ e.inverse_pose)[:2])
    assert not trail.visible(live, camera, 2, collapse=1, ending_mode='anime')
    # Legacy converge remains selectable and visibly moves the older pose.
    moving = trail.visible(live, camera, 1.7, collapse=.55, ending_mode='converge')
    assert any(not np.allclose(warp, (camera @ e.inverse_pose)[:2]) for e, warp, *_ in moving)


def test_anime_ending_rejects_unknown_mode():
    trail = EchoTrail(4, persistent=True)
    with np.testing.assert_raises(ValueError):
        trail.visible(np.zeros((10, 10), np.uint8), np.eye(3), 1, ending_mode='bad')
