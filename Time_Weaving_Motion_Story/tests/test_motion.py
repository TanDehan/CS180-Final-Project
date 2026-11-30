import cv2
import numpy as np

from timeweave.motion import CameraPath, camera_step, subject_mask
from timeweave.video import trail_color


def pan_scene(i, actor=True):
    rng = np.random.default_rng(24)
    texture = rng.integers(45, 215, (140, 460, 3), np.uint8)
    world = cv2.GaussianBlur(texture, (5, 5), 0)
    for x in range(5, 460, 19):
        cv2.rectangle(world, (x, 14), (x + 7, 30), (30, 75, 105), -1)
    frame = world[:, i*2:i*2+300].copy()
    x = 24 + 4*i
    truth = np.zeros(frame.shape[:2], bool)
    shadow = truth.copy()
    if actor:
        truth[60:105, x:x+15] = True
        shadow[100:108, x+15:x+44] = True
        frame[shadow] = np.round(frame[shadow]*0.55).astype(np.uint8)
        frame[truth] = (15, 45, 240)
    return frame, truth, shadow


def test_pan_actor_and_attached_shadow():
    frames = [pan_scene(i)[0] for i in range(0, 40, 3)]
    path = CameraPath(frames)
    assert len(set(path.shots)) == 1
    for i in (3, 6, 9):
        background, coverage = path.background(i)
        frame, truth, shadow = pan_scene(3*i)
        mask, _ = subject_mask(frame, background, coverage, 25)
        selected = mask > 0
        assert (selected & truth).sum() / (selected | truth).sum() > 0.90
        assert selected[shadow].mean() < 0.05
        assert np.abs(path.poses[i][0, 2] + 6*i) < 1.5


def test_panning_background_alone_is_quiet():
    frames = [pan_scene(i, actor=False)[0] for i in range(0, 40, 3)]
    path = CameraPath(frames)
    bg, valid = path.background(5)
    mask, _ = subject_mask(frames[5], bg, valid, 25)
    assert not mask.any()


def test_trail_palette_stays_between_green_and_blue():
    texture = np.full((3, 3), 110, np.uint8)
    hues = [cv2.cvtColor(trail_color(texture, progress) / 255, cv2.COLOR_BGR2HSV)[0, 0, 0]
            for progress in np.linspace(0, 1, 5)]
    np.testing.assert_allclose(hues, [120, 150, 180, 210, 240], atol=0.001)


def test_echoes_need_displacement_and_respect_current_silhouette():
    from timeweave.echo import EchoTrail
    trail = EchoTrail(8)
    pose = np.eye(3)
    def mask_at(x):
        mask = np.zeros((70, 160), np.uint8)
        mask[12:50, x:x+20] = 255
        return mask
    original = mask_at(10)
    for i in range(12):
        trail.advance(original, original, pose, i/30)
    assert len(trail.history) == 1
    assert not trail.visible(original, pose, 0.4)
    # The camera moves, but the actor still occupies the same place in the world.
    pan = pose.copy()
    pan[0, 2] = 14
    trail.advance(original, mask_at(24), pan, 0.5)
    assert len(trail.history) == 1
    current = mask_at(48)
    trail.advance(original, current, pan, 0.7)
    visible = trail.visible(current, pan, 0.8)
    assert len(visible) == 1
    assert not np.any(visible[0][2][current > 0])


def test_graph_cut_recovers_a_weakly_seeded_extension():
    from timeweave.matting import refine_cutout
    bg = np.full((70, 90, 3), 95, np.uint8)
    frame = bg.copy()
    frame[20:55, 25:46] = (50, 110, 180)
    motion = np.uint8((frame[:,:,0] != bg[:,:,0]) * 255)
    seed = motion.copy()
    seed[:, 42:] = 0
    result = refine_cutout(frame, bg, seed, motion)
    assert result[36,43] > 200
    assert result[36,48] < 20


def test_matte_memory_expires_and_resets():
    from timeweave.matting import MatteMemory
    memory = MatteMemory()
    mask = np.zeros((60,60),np.uint8)
    mask[18:44,21:38] = 255
    frame = cv2.cvtColor(mask,cv2.COLOR_GRAY2BGR)
    assert memory.predict(frame) is None
    memory.update(mask,True)
    for gap in range(2):
        prior = memory.predict(frame)
        assert prior[28,29] > 240
        memory.update(prior,False)
    memory.update(mask,False)
    assert memory.predict(frame) is None
    memory.update(mask,True)
    memory.reset()
    assert memory.predict(frame) is None


def test_requested_number_of_distinct_visible_poses():
    from timeweave.echo import EchoTrail
    pose = np.eye(3)
    for count in (4,8,16):
        trail = EchoTrail(count)
        for i in range(30):
            mask = np.zeros((70,180),np.uint8)
            mask[15:45, 3*i+2:3*i+13] = 255
            trail.advance(mask,mask,pose,i/30)
        visible = trail.visible(mask,pose,1.0)
        assert len({echo.serial for echo, *_ in visible}) == count


def test_limb_motion_with_fixed_center_and_unchanged_bounds():
    from timeweave.echo import EchoTrail

    trail = EchoTrail(8)
    base = np.zeros((100, 100), np.uint8)
    base[25:80, 44:56] = 255
    horizontal = base.copy()
    horizontal[42:49, 20:80] = 255
    diagonal = base.copy()
    cv2.line(diagonal, (22, 28), (77, 63), 255, 6)
    for i in range(15):
        mask = horizontal if i < 6 else diagonal
        trail.advance(mask, mask, np.eye(3), i/30)
    assert trail.serial == 2
