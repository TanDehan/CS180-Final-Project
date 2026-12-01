import cv2
import numpy as np

from timeweave.continuity import FramePair, PendingFrame, live_protection
from timeweave.echo import EchoTrail


def moving_patch():
    mask = np.zeros((96,144),np.uint8)
    mask[30:65,45:51] = 255
    rng = np.random.default_rng(5)
    texture = rng.integers(60,245,(96,144,3),dtype=np.uint8)
    first = np.where(mask[:,:,None]>0,texture,24).astype(np.uint8)
    warp = np.float32([[1,0,9],[0,1,0]])
    return first,cv2.warpAffine(first,warp,(144,96)),mask,cv2.warpAffine(mask,warp,(144,96))


def test_fast_thin_region_and_pan():
    a,b,m,n = moving_patch()
    pair = FramePair(a,b)
    sweep = pair.swept_mask(m,n,np.eye(3))
    assert np.all(sweep[37:58,51:54]>128)
    pan = np.eye(3)
    pan[0,2] = 9
    assert not pair.swept_mask(m,n,pan)[37:58,51:54].any()
    assert not pair.swept_mask(m,np.zeros_like(n),np.eye(3)).any()


def test_recover_live_pixels_without_capturing_a_pose():
    src,_,mask,_ = moving_patch()
    pair = FramePair(src,src)
    empty = np.zeros_like(mask)
    before = pair.transport(mask)
    after = pair.transport(mask,from_next=True)
    protect = live_protection(empty,before,after)
    assert np.all(protect[35:58,46:50]==255)
    assert not protect[:20].any()
    assert not live_protection(empty,before,None).any()

    class Writer:
        def send(self, frame):
            self.frame = frame

    class Inspector:
        def write(self,*args):
            assert not args[3].any()

    writer = Writer()
    red = np.empty(src.shape,np.float32)
    red[:] = [0,0,255]
    record = PendingFrame(src,src,empty,empty,empty,before,red,red,{})
    record.write(writer,Inspector(),after)
    np.testing.assert_array_equal(writer.frame[35:58,46:50],src[35:58,46:50])


def test_full_display_does_not_block_capture():
    trail = EchoTrail(16)
    for i in range(28):
        mask = np.zeros((65,180),np.uint8)
        mask[12:46,4*i+3:4*i+12] = 255
        trail.advance(mask,mask,np.eye(3),i/25)
    assert trail.serial == 28
    assert len(trail.visible(mask,np.eye(3),28/25)) == 16


def test_joint_clipped_limb_is_protected_without_a_background_halo():
    from timeweave.person import connected_live_alpha

    capture = np.zeros((60,70),np.uint8)
    capture[18:47,14:29] = 255
    raw = capture.copy()
    raw[20:25,29:49] = 240  # visible forearm missed by the landmark envelope
    raw[12:16,50:56] = 250  # separate background false positive
    evidence = raw.copy()
    raw[32:35,29:40] = 245  # connected patch without motion support
    protection = connected_live_alpha(capture,raw,evidence)
    assert np.all(protection[20:25,29:49] == 255)
    assert not capture[20:25,29:49].any()
    assert not protection[12:16,50:56].any()
    assert not protection[32:35,29:40].any()
    assert not protection[25,29:49].any()
