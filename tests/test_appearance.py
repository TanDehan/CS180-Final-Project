"""Small deterministic checks for the optional activation appearance controls."""

import cv2
import numpy as np
import pytest
from timeweave.effects import lime_mint_grade
from timeweave.video import paint_textured_pose, process_trail_video


def _patches():
    background = np.full((64, 64, 3), (32, 170, 38), np.float32)
    subject = np.full((64, 64, 3), (16, 16, 16), np.uint8)
    subject[22:42] = 160  # retain visible fabric shading
    mask = np.zeros((64, 64), np.uint8)
    mask[8:56, 8:56] = 255
    return background, subject, mask


def test_anime_bold_has_greater_ghost_coverage_than_soft_baseline():
    background, subject, mask = _patches()
    soft = background.copy()
    bold = background.copy()
    paint_textured_pose(soft, subject, np.eye(2, 3), mask, .9, .72, "soft")
    # The historical renderer washes the entire soft ghost back toward scenery.
    soft = .42 * background + .58 * soft
    paint_textured_pose(bold, subject, np.eye(2, 3), mask, .9, .72, "anime_bold")
    # The desired improvement is specifically brighter BLUE/CYAN, not just
    # a brighter green or stronger original fabric color.
    assert bold[16, 16, 0] > soft[16, 16, 0] + 35
    assert bold[16, 16, 0] > bold[16, 16, 2] + 60
    assert np.array_equal(bold[1, 1], background[1, 1])
    assert np.linalg.norm(bold[30, 30] - bold[16, 16]) > 6


def test_newer_ghost_is_more_cyan_older_ghost_more_blue():
    background, subject, mask = _patches()
    old, new = background.copy(), background.copy()
    paint_textured_pose(old, subject, np.eye(2, 3), mask, .05, .72, "anime_bold")
    paint_textured_pose(new, subject, np.eye(2, 3), mask, .95, .72, "anime_bold")
    assert new[15, 15, 1] > old[15, 15, 1] + 35  # green = cyan
    assert old[15, 15, 0] > old[15, 15, 1] + 30  # blue hue


def test_cinematic_background_is_darker_but_preserves_live_actor():
    frame = np.zeros((80, 120, 3), np.uint8)
    frame[:] = (40, 225, 50)
    frame[10:70, 30:85] = (120, 70, 55)
    mask = np.zeros(frame.shape[:2], np.uint8)
    mask[10:70, 30:85] = 255
    classic = lime_mint_grade(frame, mask, 1., "classic")
    cinematic = lime_mint_grade(frame, mask, 1., "cinematic")
    assert cinematic[4, 4, 1] < classic[4, 4, 1] - 20
    assert np.allclose(cinematic[30, 50], frame[30, 50], atol=1)
    assert np.allclose(classic[30, 50], frame[30, 50], atol=1)
    assert np.array_equal(lime_mint_grade(frame, mask, 0., "cinematic"), frame.astype(np.float32))


@pytest.mark.parametrize("option,value", [("camera_mode", "wrong"),
                                           ("ghost_style", "wrong"),
                                           ("grade_style", "wrong")])
def test_invalid_visual_preset_rejected_early(tmp_path, option, value):
    with pytest.raises(ValueError):
        process_trail_video("missing.mp4", tmp_path, **{option: value})


def test_api_exposes_controls_and_validates_values():
    from tests.test_api import request
    home = request('GET', '/').text
    for token in ('id="cameraMode"', 'id="ghostStyle"', 'id="gradeStyle"'):
        assert token in home
    for field in ('camera_mode', 'ghost_style', 'grade_style'):
        response = request('POST', '/api/demo', data={'output_mode': 'activation', field: 'invalid'})
        assert response.status_code == 400


def test_anime_ending_still_available():
    from timeweave.echo import EchoTrail
    mask = np.zeros((70, 120), np.uint8)
    mask[15:55, 15:35] = 255
    echo = EchoTrail(3, persistent=True)
    echo.advance(np.zeros((70, 120, 3), np.uint8), mask, np.eye(3), 0.)
    # With no camera movement the ending leaves the captured pose in place.
    active = echo.visible(np.zeros_like(mask), np.eye(3), 1., collapse=0., ending_mode="anime")
    ending = echo.visible(np.zeros_like(mask), np.eye(3), 1.5, collapse=.20, ending_mode="anime")
    assert active and ending
    np.testing.assert_allclose(active[0][1], ending[0][1])
