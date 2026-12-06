"""Regression: the slow world should not be disabled just because the actor
only reveals the background several seconds after activation begins."""
import cv2
import numpy as np
from timeweave.independent import clean_plate, render_selected_from_arrays


def test_late_background_reveal_preserves_requested_slow_world(tmp_path):
    rng = np.random.default_rng(25)
    h, w = 88, 160
    background = (rng.integers(35, 230, size=(h, w, 3), dtype=np.uint8) // 2 + 62).astype(np.uint8)
    frames, masks = [], []
    for i in range(96):
        frame = background.copy()
        mask = np.zeros((h, w), np.uint8)
        x = 32 if i < 60 else 126  # The left background is exposed *late*.
        cv2.rectangle(frame, (x, 25), (x + 19, 72), (25, 35, 55), -1)
        cv2.rectangle(mask, (x, 25), (x + 19, 72), 255, -1)
        other_x = 80 + round(.6 * i)
        cv2.rectangle(frame, (other_x, 38), (other_x + 13, 73), (30, 165, 120), -1)
        frames.append(frame)
        masks.append(mask)
    assert clean_plate(frames, masks, 10, radius=36).coverage < .75
    assert clean_plate(frames, masks, 10, radius=95, max_neighbors=40).coverage >= .75
    result = render_selected_from_arrays(
        frames, masks, tmp_path / 'activation.mp4', 12,
        start=.5, end=6.5, world_speed=.1,
        world_interpolation='nearest', count=2,
        grade_style='classic', ghost_style='soft')
    assert result['world_speed_requested'] == .1
    assert result['world_speed_applied'] == .1
    assert result['world_warning'] is None
    assert result['background_rescued_frames'] > 0
