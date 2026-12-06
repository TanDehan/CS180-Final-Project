"""Keep the unselected puncher's hand out of SAM-selected actor afterimages.

The synthetic mask tests do not claim to validate real SAM2 inference. They
validate the mask/texture compositor and the SAM2 multi-object API contract.
"""
from contextlib import nullcontext

import cv2
import numpy as np

from timeweave.independent import (
    ghost_pixels_not_over_opponent, protect_actor_from_opponent,
    recover_live_subject, render_selected_from_arrays,
)
from timeweave.sam import SamTracker


def test_opponent_pixels_are_removed_from_saved_poses_and_current_exposure():
    actor = np.zeros((70, 120), np.uint8)
    actor[8:65, 55:90] = 255
    puncher = np.zeros_like(actor)
    puncher[28:42, 18:76] = 255  # puncher's fist crosses selected actor
    cleaned = protect_actor_from_opponent(actor, puncher)
    assert np.count_nonzero(cleaned & puncher) == 0
    assert cleaned[15, 70] == 255  # selected head still available
    assert cleaned[35, 68] == 0  # contaminated hand area gone
    exposure = actor.copy()
    claimed = np.zeros_like(actor)
    world_puncher = np.zeros_like(actor)
    world_puncher[15:44, 62:92] = 255
    allowed = ghost_pixels_not_over_opponent(exposure, claimed, world_puncher)
    assert allowed[28, 68] == 0
    assert allowed[52, 68] == 255


def test_opponent_masks_propagate_with_sam2_object_ids_without_swapping(monkeypatch):
    """SAM2's object-id order may differ from our selection order."""
    import timeweave.sam as sam_module
    monkeypatch.setattr(sam_module, 'scene_discontinuity', lambda *a: False)

    class FakeTorch:
        @staticmethod
        def inference_mode():
            return nullcontext()

    class Predictor:
        def __init__(self):
            self.points = []
            self.carried = []
        def init_state(self, **kwargs):
            from pathlib import Path
            return len(list(Path(kwargs['video_path']).glob('*.jpg')))
        def add_new_points_or_box(self, state, frame_idx, obj_id, points=None, labels=None, box=None):
            self.points.append((obj_id, np.asarray(points).copy(), np.asarray(labels).tolist()))
        def add_new_mask(self, state, frame_idx, obj_id, mask):
            self.carried.append(obj_id)
        def propagate_in_video(self, state):
            selected = np.full((48, 80), -1., dtype=np.float32)
            selected[8:40, 50:76] = 1
            puncher = np.full((48, 80), -1., dtype=np.float32)
            puncher[18:34, 12:55] = 1
            # Deliberately return object 2 BEFORE object 1.
            class FakeTensor:
                def __init__(self, data): self.data = data
                def __getitem__(self, key): return FakeTensor(self.data[key])
                def __gt__(self, value): return FakeTensor(self.data > value)
                def cpu(self): return self
                def numpy(self): return self.data
            logits = FakeTensor(np.stack([puncher, selected])[:, None])
            for i in range(state):
                yield i, [2, 1], logits

    tracker = SamTracker.__new__(SamTracker)
    tracker.torch = FakeTorch()
    tracker.predictor = Predictor()
    frames = [(i/12, np.zeros((48,80,3),np.uint8)) for i in range(18)]
    def prompt(t, frame):
        return {'points': np.array([[68,21],[20,24]],np.float32),
                'labels': np.array([1,0],np.int32)} if t < 0.1 else None
    tracked = list(tracker.track(frames,prompt,protect_others=True))
    assert len(tracked) == 18
    for _, _, selected, other in tracked:
        assert selected[12, 65] == 255
        assert other[25, 20] == 255
        assert selected[25, 20] == 0
    assert [c[0] for c in tracker.predictor.points] == [1, 2]
    assert tracker.predictor.carried.count(1) == 1
    assert tracker.predictor.carried.count(2) == 1


def test_simulated_render_protects_opponent_and_records_coverage(tmp_path):
    from tests.test_selected_world import scene
    frames, masks, _ = scene(n=32)
    protected = []
    for i, f in enumerate(frames):
        m = np.zeros(f.shape[:2], np.uint8)
        # Create a fixed, recognizable opponent foreground, including the arm.
        m[18:80, 95:128] = 255
        m[28:40, 65:128] = 255
        protected.append(m)
        # Simulate an imperfect selected mask including a forearm section.
        if 8 <= i <= 15:
            masks[i][28:40, 65:72] = 255
    out = tmp_path/'protected.mp4'
    info = render_selected_from_arrays(frames, masks, out, 10, count=5,
                                       start=.3,end=2.8,world_speed=.2,
                                       clip_mode='highlight',world_interpolation='nearest',
                                       occluder_masks=protected,coverage_threshold=0.)
    assert info['frames'] == len(frames)
    assert info['opponent_protection_frames'] == len(frames)
    cap = cv2.VideoCapture(str(out))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == len(frames)
    assert cap.read()[0]
    cap.release()


def test_selected_sam_entrypoint_routes_red_points_to_second_object(monkeypatch, tmp_path):
    from timeweave import independent
    frames = [np.zeros((48,80,3),np.uint8) for _ in range(20)]
    calls = []
    class FakeTracker:
        def __init__(self, resolution):
            pass
        def track(self, decoded, seed_at, *, protect_others=False):
            calls.append(protect_others)
            for t, frame in decoded:
                selected = np.zeros(frame.shape[:2],np.uint8)
                selected[5:40,45:70] = 255
                other = np.zeros_like(selected)
                other[8:40,5:32] = 255
                if protect_others:
                    yield (t, frame, selected, other)
                else:
                    yield (t, frame, selected)
    def fake_read(src, quick):
        return frames, np.arange(len(frames))/12., 12.
    class Captured(Exception): pass
    def fake_render(frames,masks,output,fps,**kwargs):
        assert kwargs['occluder_masks'] is not None
        assert kwargs['occluder_masks'][3][15,10] == 255
        raise Captured
    monkeypatch.setattr(independent,'SamTracker',FakeTracker)
    monkeypatch.setattr(independent,'read_clip',fake_read)
    monkeypatch.setattr(independent,'render_selected_from_arrays',fake_render)
    import pytest
    with pytest.raises(Captured):
        independent.process_selected_activation('dummy',tmp_path,
            points=[{'x':.7,'y':.4,'label':1},{'x':.2,'y':.4,'label':0}],
            extraction_model='sam_fast')
    assert calls == [True]


def test_live_subject_recovery_fills_source_time_occlusion_hole():
    h, w = 80, 120
    frames, masks, others = [], [], []
    for i in range(5):
        frame = np.zeros((h, w, 3), np.uint8)
        actor = np.zeros((h, w), np.uint8)
        actor[12:72, 62:96] = 255
        frame[actor > 0] = (60, 80, 210)
        other = np.zeros((h, w), np.uint8)
        # Only the middle frame has a punch crossing the torso.
        if i == 2:
            other[34:44, 46:84] = 255
            actor[34:44, 62:84] = 0
            frame[34:44, 46:84] = (10, 220, 20)
        frames.append(frame)
        masks.append(actor)
        others.append(other)
    protection, restored, missing = recover_live_subject(frames, frames[2], masks[2], 2, masks, others)
    # The hole inside the actor should be protected and reconstructed.
    assert missing[38, 72] == 255
    assert protection[38, 72] == 255
    np.testing.assert_allclose(restored[38, 72], [60, 80, 210], atol=8)


def test_world_opponent_matte_moves_with_interpolated_world():
    from timeweave.independent import world_opponent_mask
    h, w = 48, 96
    earlier = np.zeros((h,w), np.uint8)
    later = np.zeros_like(earlier)
    earlier[12:28, 15:25] = 255
    later[12:28, 19:29] = 255
    forward = np.zeros((h,w,2), np.float32)
    backward = np.zeros_like(forward)
    forward[:,:,0] = 4.
    backward[:,:,0] = -4.
    intermediate = world_opponent_mask(earlier, later, .5, flow_fields=(forward, backward))
    assert intermediate[18, 22] == 255
    assert intermediate[18, 12] == 0
    np.testing.assert_array_equal(world_opponent_mask(earlier, later, 0), earlier)


def test_world_person_pixels_cover_ghost_but_fast_actor_is_foreground(monkeypatch):
    import timeweave.independent as independent
    monkeypatch.setattr(independent, 'lime_mint_grade', lambda img, alpha, strength, style: img.astype(np.float32))
    from timeweave.independent import composite_world_opponent
    # Blue/cyan ghost painted over a 0.1x world opponent, then copy the
    # opponent on top; fast actor pixels are subsequently restored last.
    h, w = 48, 80
    plate = np.zeros((h,w,3), np.uint8)
    plate[12:38, 10:34] = (30, 60, 210)
    opponent = np.zeros((h,w), np.uint8)
    opponent[12:38, 10:34] = 255
    painted = np.full((h,w,3), (230, 170, 20), np.float32)
    result = composite_world_opponent(painted, plate, opponent, 1., 'classic')
    assert np.linalg.norm(result[20,20] - plate[20,20]) < 20
    # The unrelated background outside opponent is not modified.
    np.testing.assert_allclose(result[4,4], painted[4,4], atol=0.1)
    fast_actor = np.zeros_like(opponent)
    fast_actor[21:31,25:47] = 255
    source = np.full_like(plate, (45, 230, 130))
    matte = fast_actor.astype(np.float32)/255.
    result = result*(1-matte[:,:,None]) + source.astype(np.float32)*matte[:,:,None]
    np.testing.assert_allclose(result[24,28], source[24,28], atol=1)
    np.testing.assert_allclose(result[18,18], plate[18,18], atol=20)


def test_independent_ui_supports_puncher_selection_and_world_speeds():
    import server
    html = (server.WEB/'video.html').read_text()
    script = (server.WEB/'subject-picker.js').read_text()
    video_script = (server.WEB/'video.js').read_text()
    assert 'id="count" min="2" max="24" value="8"' in html
    assert "detail.max = independent() ? '24' : '12'" in script
    assert 'id="markOpponent" aria-pressed="false">Protect puncher' in html
    assert 'No puncher mask yet; mark the puncher in red if present.' in script
    assert 'Continue without an opponent mask?' in video_script
    for control, values in [('worldSpeed', ('0', '0.05', '0.1', '0.5', '0.8', '1')),
                            ('actorSpeed', ('0.5', '0.8', '1', '2', '4'))]:
        options = html.split(f'<select id="{control}"', 1)[1].split('</select>', 1)[0]
        for value in (*values, 'custom'):
            assert f'<option value="{value}">' in options
        assert f'id="{control}Custom" type="number"' in html
