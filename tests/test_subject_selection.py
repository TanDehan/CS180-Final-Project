"""Regression tests: explicit person choice must override largest-moving-object heuristic."""
import numpy as np
import cv2
from fastapi.testclient import TestClient

from timeweave.motion import subject_mask
from timeweave.target import TargetPath
from server import app


def two_person_frame(index=0):
    background = np.full((120, 220, 3), (63, 75, 96), np.uint8)
    frame = background.copy()
    # Large distractor on the LEFT; small target on the RIGHT.
    cv2.rectangle(frame, (18 + index, 24), (55 + index, 94), (20, 35, 240), -1)
    cv2.rectangle(frame, (153 + 2 * index, 35), (172 + 2 * index, 94), (225, 95, 23), -1)
    return frame, background


def test_click_preference_overrides_largest_mover():
    frame, background = two_person_frame()
    valid = np.ones(frame.shape[:2], np.uint8)
    automatic, first = subject_mask(frame, background, valid, 25)
    chosen, second = subject_mask(frame, background, valid, 25,
                                  select_center=(163, 65), strict=True)
    assert first[0] < 70
    assert second[0] > 150
    assert chosen[65, 163] == 255
    assert chosen[65, 35] == 0
    assert automatic[65, 35] == 255
    # Strict selection never falls back to the large wrong person.
    missing, where = subject_mask(frame, background, valid, 25,
                                  select_center=(110, 10), strict=True)
    assert where is None and not missing.any()


def test_target_path_tracks_chosen_person_in_both_directions():
    frames, backgrounds = [], []
    for i in range(11):
        frame, bg = two_person_frame(i)
        frames.append(frame)
        backgrounds.append(bg)
    class FakePath:
        def __init__(self):
            self.frames = frames
            self.shots = [0] * len(frames)
            self.poses = [np.eye(3)] * len(frames)
        def background(self, index):
            return backgrounds[index], np.ones(frames[index].shape[:2], np.uint8)
    path = FakePath()
    times = np.arange(11)/10
    # Select right person in the MIDDLE of the video.
    target = TargetPath(path, times, 25, (163+2*5)/220, 65/120, .5)
    assert target.center_for_anchor(0)[0] > 150
    assert target.center_for_anchor(10)[0] > 170
    for i in (0, 5, 10):
        hint = target.center_for_anchor(i)
        mask, center = subject_mask(frames[i], backgrounds[i], np.ones((120,220),np.uint8),25,
                                    select_center=hint, strict=True)
        assert center[0] > 140
        assert mask[65, 35+i] == 0


def test_bad_or_incomplete_selection_rejected():
    client = TestClient(app)
    for payload in ({'target_x': '0.2'},
                    {'target_x':'1.5','target_y':'0.3','target_time':'0.2'}):
        response = client.post('/api/demo', data={'output_mode':'both', **payload})
        assert response.status_code == 400


def test_picker_is_present_on_video_page():
    html = TestClient(app).get('/').text
    assert 'sourcePreview' in html
    assert 'subjectPickStatus' in html
    assert 'clearSubject' in html
