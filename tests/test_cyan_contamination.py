"""Fast, deterministic tests for 1x punch vs 0.1x world cyan contamination.

All masks in this suite are synthetic. SAM2 inference must be tested locally.
"""
import cv2
import numpy as np

from timeweave.independent import (
    source_time_contact_protection, source_time_missing_body,
    source_occlusion_capture_unsafe, ghost_pixels_not_over_protection,
    repair_short_opponent_gaps, stabilize_world_opponent_mask,
    composite_world_opponent, render_selected_from_arrays,
)
from timeweave.sam import _forward_short_opponent_carry, SamTracker


def mask(h=70, w=120, *, rect=None):
    m = np.zeros((h, w), np.uint8)
    if rect:
        x0, y0, x1, y1 = rect
        m[y0:y1, x0:x1] = 255
    return m


def test_source_time_punch_blocks_only_temporally_confirmed_missing_actor_pixels():
    live = mask(rect=(60, 10, 90, 65))
    current = live.copy()
    # A genuine missing stripe under the puncher's source-time arm.
    current[32:43, 60:78] = 0
    puncher = mask(rect=(25, 32, 78, 43))
    distant = mask(rect=(3, 10, 34, 61))
    tracked_actor = [live, current, live]
    tracked_other = [distant, puncher, distant]
    missing = source_time_missing_body(tracked_actor, tracked_other, 1)
    assert missing[37, 66] == 255
    assert missing[22, 66] == 0
    contact = source_time_contact_protection(current, puncher, missing=missing)
    assert contact[37, 66] == 255
    assert contact[37, 49] == 0  # Most of the arm must NOT suppress ghosts.
    echo = mask(rect=(38, 20, 67, 62))
    block = cv2.bitwise_or(current, cv2.bitwise_or(distant, contact))
    allowed = ghost_pixels_not_over_protection(echo, mask(), block)
    assert allowed[37, 66] == 0
    assert allowed[54, 43] == 255
    assert allowed[25, 20] == 0
    assert source_occlusion_capture_unsafe(current, puncher, mask(), missing=missing)


def test_puncher_very_close_does_not_suppress_old_ghost_or_reject_new_capture():
    actor = mask(rect=(60, 10, 90, 65))
    near = mask(rect=(25, 32, 59, 43)) # One pixel gap, no actual missing torso.
    tracked_actor = [actor.copy() for _ in range(3)]
    tracked_other = [mask(rect=(3, 10, 34, 61)), near,
                     mask(rect=(3, 10, 34, 61))]
    missing = source_time_missing_body(tracked_actor, tracked_other, 1)
    assert not np.any(missing)
    contact = source_time_contact_protection(actor, near, missing=missing)
    assert not np.any(contact)
    # An earlier ghost can legitimately occupy the gap near the puncher.
    assert ghost_pixels_not_over_protection(mask(rect=(35, 20, 60, 62)),
                                             mask(), contact)[36, 58] == 255
    assert not source_occlusion_capture_unsafe(actor, near, mask(), missing=missing)


def test_source_arm_inside_full_visible_body_is_not_a_missing_body_region():
    actor = mask(rect=(60, 10, 90, 65))
    # Synthetic foreground overlap in raw masks: actor is still completely
    # intact. There is no missing body evidence, so don't reject a ghost.
    other = mask(rect=(25, 32, 78, 43))
    missing = source_time_missing_body([actor]*3, [mask(),other,mask()], 1)
    assert not np.any(missing)
    assert not source_occlusion_capture_unsafe(actor, other, mask(), missing=missing)


def test_source_protection_does_not_erase_ghost_when_people_are_separate():
    live = mask(rect=(75, 10, 95, 66))
    puncher = mask(rect=(3, 10, 30, 62))
    contact = source_time_contact_protection(live, puncher)
    assert not np.any(contact)
    assert not np.any(source_time_contact_protection(live, mask()))


def test_short_missing_opponent_mask_uses_flow_but_long_loss_is_reportable():
    h, w = 70, 120
    frames = []
    masks = []
    for i in range(12):
        f = np.full((h, w, 3), 35, np.uint8)
        f[:, :, 0] = np.tile(np.arange(w, dtype=np.uint8), (h, 1))
        cv2.rectangle(f, (12+i, 20), (29+i, 60), (50, 90, 220), -1)
        frames.append(f)
        masks.append(mask(h,w,rect=(12+i,20,30+i,61)))
    for i in (3, 4, 7, 8, 9, 10):
        masks[i][:] = 0
    repaired, count = repair_short_opponent_gaps(frames, masks, max_gap=2)
    assert count == 2
    assert repaired[3][35, 18] == 255
    assert repaired[4][35, 19] == 255
    for i in (7, 8, 9, 10):
        assert not repaired[i].any(), 'long tracking gaps should not be fabricated'


def test_sam_window_keeps_opponent_id_after_short_terminal_missing_mask(monkeypatch):
    frame = np.zeros((48, 80, 3), np.uint8)
    actor = mask(48,80,rect=(50,5,75,40))
    other = mask(48,80,rect=(8,12,28,41))
    window = [(i/12,frame.copy()) for i in range(16)]
    entries = [(actor, other) for _ in range(14)] + [(actor,None),(actor,None)]
    carried = _forward_short_opponent_carry(window,entries)
    assert carried is not None and carried[20,15] == 255
    # A >3 frame loss does not silently create a new identity.
    many = [(actor, other) for _ in range(10)] + [(actor,None)]*6
    assert _forward_short_opponent_carry(window,many) is None

    def fake_window(self, frames, seed_at, carry, protect_others=False):
        if carry is None:
            return entries
        assert carry[2] is not None and carry[2][20,15] == 255
        return [(actor,other) for _ in frames]
    monkeypatch.setattr(SamTracker, '_track_window', fake_window)
    import timeweave.sam as sam
    monkeypatch.setattr(sam, 'scene_discontinuity', lambda *args: False)
    tracker = SamTracker.__new__(SamTracker)
    decoded = [(i/12,frame.copy()) for i in range(20)]
    tracked = list(tracker.track(decoded, lambda t,f: None, protect_others=True))
    assert len(tracked) == 20
    assert tracked[16][3][20,15] == 255


def test_cyan_fix_keeps_persistent_pose_count_and_slow_speed(tmp_path):
    from tests.test_selected_world import scene
    frames, masks, _ = scene(n=34)
    other = []
    for i in range(34):
        opponent = np.zeros_like(masks[i])
        opponent[25:78, 112:130] = 255
        if i >= 18:
            opponent[35:43, 65:115] = 255
            masks[i][35:43, 65:78] = 0
        other.append(opponent)
    result = render_selected_from_arrays(frames, masks, tmp_path/'cyan.mp4', 10,
           start=.3, end=3.1, count=12, world_speed=.1, ending_mode='converge',
           world_interpolation='nearest', occluder_masks=other,
           coverage_threshold=0.)
    assert result['frames'] == 34
    assert result['ghost_limit'] == 12
    assert result['world_speed_applied'] == .1
    assert result['opponent_missing_mask_frames'] == 0
    assert (tmp_path/'cyan.mp4').stat().st_size > 1200


def test_partial_world_opponent_head_mask_is_recovered_but_unrelated_blob_rejected():
    # Three identical source frames, with one frame's SAM mask missing the head.
    h, w = 80, 120
    frames = []
    complete = mask(h, w, rect=(52, 15, 77, 70))
    for i in range(3):
        f = np.full((h, w, 3), 60, np.uint8)
        f[complete > 0] = (200, 100, 80)
        frames.append(f)
    partial = complete.copy()
    partial[15:27, 52:77] = 0
    assert partial[18, 60] == 0
    result = stabilize_world_opponent_mask(frames, [complete, partial, complete], 1)
    assert result[18, 60] == 255, 'temporally observed head must remain protected'
    assert result[48, 60] == 255
    # A completely wrong person's mask in a distant location cannot be added.
    distant = mask(h,w,rect=(5,12,28,66))
    result_wrong = stabilize_world_opponent_mask(frames, [distant,partial,distant], 1)
    assert result_wrong[18, 60] == 0


def test_world_time_opponent_head_is_repainted_above_cyan_ghost():
    h, w = 80, 120
    complete = mask(h,w,rect=(52,15,77,70))
    partial = complete.copy(); partial[15:27,52:77] = 0
    plate = np.full((h,w,3), 75, np.uint8)
    plate[complete>0] = (25,35,45)
    frames = [plate.copy() for _ in range(3)]
    restored_mask = stabilize_world_opponent_mask(frames,[complete,partial,complete],1)
    cyan = np.zeros((h,w,3), np.float32)
    cyan[:]=(235,150,30)  # strongly blue in BGR, overlapping the missing head
    from timeweave.effects import lime_mint_grade
    expected = lime_mint_grade(plate, np.zeros((h,w),np.uint8), 1.,'cinematic')
    result = composite_world_opponent(cyan,plate,restored_mask,1.,'cinematic')
    np.testing.assert_allclose(result[18,60],expected[18,60],atol=0.1)
    assert np.linalg.norm(result[18,60]-cyan[18,60])>80
    np.testing.assert_allclose(result[4,5],cyan[4,5],atol=.1)
