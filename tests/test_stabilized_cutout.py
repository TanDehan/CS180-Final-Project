"""Regression tests for the opt-in temporal repair (no SAM model required)."""
from pathlib import Path
import cv2
import numpy as np
import pytest
from timeweave.stabilized_cutout import StabilizedCutout, _bridge_shape, _anchor_from_donor

VIDEO = Path('/mnt/data/normal(2).MOV')
MASK_CLEAR = Path('/mnt/data/cv_occlusion_v2/mask213.npy')
MASK_OCCLUDED = Path('/mnt/data/cv_occlusion_v2/mask229.npy')


def frame_at(cap, t):
    cap.set(cv2.CAP_PROP_POS_MSEC,round(t*1000))
    ok,frame=cap.read()
    assert ok
    return cv2.resize(frame,(640,360),interpolation=cv2.INTER_AREA)


@pytest.mark.skipif(not (VIDEO.exists() and MASK_CLEAR.exists() and MASK_OCCLUDED.exists()),
                    reason='Requires the actual footage and saved reference SAM masks')
def test_real_saved_sam_frame_anchor_recovers_diagonal_gap():
    cap=cv2.VideoCapture(str(VIDEO))
    clear=frame_at(cap,2.13)
    occluded=frame_at(cap,2.29)
    cap.release()
    m0=np.load(MASK_CLEAR)
    m1=np.load(MASK_OCCLUDED)
    # This artificial opponent mask is deliberately labeled as a PROXY: it
    # targets the damaged diagonal area. It is NOT a real opponent SAM mask.
    k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(39,39))
    opponent=np.uint8((cv2.morphologyEx(m1,cv2.MORPH_CLOSE,k)>0)&(m1==0))*255
    output=_anchor_from_donor(clear,occluded,m0,m1,np.zeros_like(m0),opponent)
    assert output is not None
    rgb,patch=output
    assert 500 < int(patch.sum()) <= int(.12*np.count_nonzero(m1))
    assert not np.any(patch&(m1>0))
    assert rgb.shape==occluded.shape


@pytest.mark.skipif(not (VIDEO.exists() and MASK_CLEAR.exists() and MASK_OCCLUDED.exists()),
                    reason='Requires the saved reference footage/masks')
def test_model_free_proximity_must_not_create_body():
    cap=cv2.VideoCapture(str(VIDEO))
    clear=frame_at(cap,2.13)
    cap.release()
    mask=np.load(MASK_CLEAR)
    ys,xs=np.where(mask>0)
    # Arm entirely to the left and not intersecting the person's visible
    # contour or bridging a connected internal gap.
    opponent=np.zeros_like(mask)
    x=max(0,int(xs.min())-30)
    opponent[int(ys.min()):int(ys.max())+1,max(0,x-18):x]=255
    assert _bridge_shape(mask,opponent).sum()==0
    engine=StabilizedCutout([clear.copy() for _ in range(5)],
        [mask.copy() for _ in range(5)],
        [opponent.copy() for _ in range(5)],fps=24)
    assert not engine.refs
    matte,rgb,patch=engine.repair(2)
    assert not np.any(patch)
    assert np.array_equal(matte,mask)
    assert np.array_equal(rgb,clear.astype(np.float32))


def test_strict_fraction_and_visible_pixels_on_proposed_patch():
    # Isolated finite geometry, no frame or SAM dependency: the cap must hold.
    from timeweave.stabilized_cutout import _select_patches
    proposal=np.zeros((60,80),bool)
    proposal[10:25,10:30]=True
    proposal[30:35,20:25]=True
    accepted=_select_patches(proposal,305)
    assert int(accepted.sum())<=305
    assert not np.any(accepted&~proposal)


def test_degenerate_inputs_are_noop():
    x=np.zeros((60,100,3),np.uint8)
    m=np.zeros((60,100),np.uint8)
    engine=StabilizedCutout([x.copy() for _ in range(4)],
                   [m.copy() for _ in range(4)],
                   [m.copy() for _ in range(4)],fps=24)
    assert engine.refs==[]
    a,b,c=engine.repair(1)
    assert not np.any(a) and not np.any(c)


@pytest.mark.skipif(not (VIDEO.exists() and MASK_CLEAR.exists() and MASK_OCCLUDED.exists()),
                    reason='Requires real footage/masks')
def test_temporal_anchor_tracks_into_adjacent_proxy_frame():
    from sys import path
    import sys
    path.insert(0,'/mnt/data/amodal_contour_test')
    from temporal_stabilized_probe import proxy_mask
    cap=cv2.VideoCapture(str(VIDEO))
    times=[2.13,2.21,2.25,2.29,2.33]
    frames=[frame_at(cap,t) for t in times]
    cap.release()
    clear=np.load(MASK_CLEAR)
    anchor=np.load(MASK_OCCLUDED)
    masks=[clear]
    opponents=[np.zeros_like(clear)]
    # These interpolated masks are FLOW PROXIES, not actual SAM predictions.
    for t,frame in zip(times[1:],frames[1:]):
        if t==2.29:
            m=anchor.copy()
        else:
            m=proxy_mask(frame,frames[3],anchor)
        masks.append(m)
        k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(39,39))
        opponents.append(np.uint8((cv2.morphologyEx(m,cv2.MORPH_CLOSE,k)>0)&(m<=50))*255)
    engine=StabilizedCutout(frames,masks,opponents,24)
    assert engine.refs
    amounts=[]
    for i in (1,2,3,4):
        a,b,c=engine.repair(i)
        amounts.append(np.count_nonzero(c))
        assert np.count_nonzero(c)<=int(.12*np.count_nonzero(masks[i]))
        assert not np.any((c>0)&(masks[i]>50))
        assert np.array_equal(b[masks[i]>50],frames[i][masks[i]>50].astype(np.float32))
    assert sum(amounts)>500
    # Must not drop to zero at 2.25 simply because a donor was re-selected.
    assert all(x>1000 for x in amounts), f"Abrupt patch dropout: {amounts}"
