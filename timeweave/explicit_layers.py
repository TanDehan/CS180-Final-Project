"""Isolated, model-agnostic two-timeline compositor experiment.

No afterimages, grade, pose prediction, or texture hallucination. All masks must
be *visible* instance masks in source-frame coordinates. Returns invalid pixels
instead of pretending unknown background was reconstructed.
"""
from dataclasses import dataclass
import cv2
import numpy as np

@dataclass
class Background:
    image: np.ndarray
    known: np.ndarray          # bool mask: genuinely observed scenery
    donor_count: np.ndarray    # per-pixel independent supporting observations
    confidence: float          # genuinely observed background coverage inside holes
    estimated: np.ndarray      # tiny gaps filled by inpainting, NOT observed data

def binary(mask):
    return (np.asarray(mask)>0).astype(np.uint8)

def _warp_rgb(image, H, shape):
    h,w=shape
    return cv2.warpPerspective(image,H,(w,h),flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT)

def _warp_mask(mask,H,shape):
    h,w=shape
    return cv2.warpPerspective(binary(mask),H,(w,h),flags=cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_CONSTANT)>0

def estimate_background_transform(source, target, source_exclusion, target_exclusion):
    """Source-camera -> target-camera homography from *background-only* features.

    Return None rather than warping unstable views or subjects into the plate.
    """
    if source.shape!=target.shape:
        return None
    h,w=target.shape[:2]
    invalid_a=cv2.dilate(binary(source_exclusion),np.ones((9,9),np.uint8))
    invalid_b=cv2.dilate(binary(target_exclusion),np.ones((9,9),np.uint8))
    available=(invalid_a==0)&(invalid_b==0)
    src_gray=cv2.cvtColor(source,cv2.COLOR_BGR2GRAY)
    tgt_gray=cv2.cvtColor(target,cv2.COLOR_BGR2GRAY)
    if available.mean()>.35 and np.mean(abs(src_gray.astype('int16')-tgt_gray.astype('int16'))[available]<10)>.80:
        return np.eye(3,dtype=np.float64)
    orb=cv2.ORB_create(nfeatures=1100,fastThreshold=8)
    ka,da=orb.detectAndCompute(src_gray,np.uint8(~invalid_a)*255)
    kb,db=orb.detectAndCompute(tgt_gray,np.uint8(~invalid_b)*255)
    if da is None or db is None or len(da)<16 or len(db)<16:
        return None
    knn=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da,db,k=2)
    good=[a for a,b in knn if a.distance<.77*b.distance]
    if len(good)<14:
        return None
    a=np.float32([ka[m.queryIdx].pt for m in good])
    b=np.float32([kb[m.trainIdx].pt for m in good])
    H,inliers=cv2.findHomography(a,b,cv2.RANSAC,3.)
    if H is None or inliers is None or int(inliers.sum())<12 or np.mean(inliers)<.5:
        return None
    corners=np.float32([[[0,0]],[[w-1,0]],[[w-1,h-1]],[[0,h-1]]])
    projected=cv2.perspectiveTransform(corners,H)[:,0]
    area=cv2.contourArea(projected.astype('float32'))
    if not np.isfinite(projected).all() or not (.4*w*h<area<2.3*w*h):
        return None
    warped=_warp_rgb(source,H,(h,w))
    support=_warp_mask(np.uint8(1-invalid_a)*255,H,(h,w)) & (invalid_b==0)
    if support.mean()<.18 or np.mean(np.abs(warped.astype('int16')-target.astype('int16'))[support]<35)<.6:
        return None
    return H

def build_background(frames,actor_masks,opponent_masks,anchor,*,transforms=None,
                     min_donors=2,max_donors=40,donor_indices=None):
    """Reconstruct the scene in the CURRENT camera view, excluding BOTH people.

    Unknown holes remain flagged. Unlike the old world plate, opponent pixels
    cannot be chosen as background donors. `transforms[j]` optionally provides
    verified source-frame j -> current-camera homographies (for test or VO).
    """
    n=len(frames)
    assert n==len(actor_masks)==len(opponent_masks) and 0<=anchor<n
    shape=frames[anchor].shape[:2]
    h,w=shape
    both=[binary(a)|binary(b) for a,b in zip(actor_masks,opponent_masks)]
    holes=cv2.dilate(both[anchor],np.ones((5,5),np.uint8))>0
    known_anchor=~holes
    selections=[j for j in (range(n) if donor_indices is None else donor_indices) if j!=anchor]
    selections.sort(key=lambda j:abs(j-anchor))
    # A caller may restrict donors to confirmed tracked frames. Never infer
    # that an empty SAM mask is a genuinely unoccupied frame.
    # Spread donors if there are many, to expose background after people move.
    if len(selections)>max_donors:
        selections=[selections[k] for k in np.linspace(0,len(selections)-1,max_donors).astype(int)]
    candidates=[]
    for j in selections:
        if transforms is not None:
            H=transforms.get(j)
        else:
            H=estimate_background_transform(frames[j],frames[anchor],both[j],both[anchor])
        if H is None:
            continue
        src_valid=cv2.erode(1-both[j],np.ones((5,5),np.uint8))
        obs=_warp_mask(src_valid*255,H,shape)
        if not (obs & holes).any():
            continue
        obs &= _warp_mask(np.ones((h,w),np.uint8)*255,H,shape)
        candidate=_warp_rgb(frames[j],H,shape)
        candidates.append((candidate,obs))
    image=frames[anchor].copy()
    support=np.zeros((h,w),dtype=np.uint16)
    if candidates:
        vals=np.stack([c for c,v in candidates]).astype(np.float32)
        valid=np.stack([v for c,v in candidates])
        support=valid.sum(axis=0).astype(np.uint16)
        # Median over *valid* samples, not zeros from masked people.
        masked=np.where(valid[:,:,:,None],vals,np.nan)
        with np.errstate(all='ignore'):
            sorted_vals=np.sort(np.where(np.isfinite(masked),masked,np.inf),axis=0)
        mid=(np.maximum(support.astype('int32')-1,0)//2)
        yy,xx=np.ogrid[:h,:w]
        chosen=sorted_vals[mid,yy,xx]
        good=holes & (support>=min_donors) & np.isfinite(chosen).all(axis=2)
        image[good]=np.uint8(np.clip(chosen[good],0,255))
    else:
        good=np.zeros((h,w),dtype=bool)
    known=known_anchor|good
    # Only cosmetic *small* scenery gaps may be inpainted. Keep this provenance
    # separate from actually observed background; substantial gaps are invalid.
    missing=holes & ~good
    estimated=np.zeros((h,w),dtype=bool)
    if 0<int(missing.sum())<=int(.01*h*w):
        nlabels,labels,stats,_=cv2.connectedComponentsWithStats(missing.astype(np.uint8))
        if nlabels <= 1 or max(stats[1:,cv2.CC_STAT_AREA],default=0)<=int(.007*h*w):
            image=cv2.inpaint(image,np.uint8(missing)*255,3,cv2.INPAINT_TELEA)
            estimated=missing.copy()
    return Background(image,known,support,float(good.sum()/max(1,holes.sum())),estimated)

def _composite(bottom,top,mask,*,blur=0.65):
    # Segmentation feathering ONLY around valid visible edges.
    a=binary(mask).astype('float32')
    if blur>0:
        a=cv2.GaussianBlur(a,(3,3),blur)
    a=a[:,:,None]
    return np.uint8(np.clip(bottom.astype('float32')*(1-a)+top.astype('float32')*a,0,255))

def render_two_timeline_frame(frames,actor_masks,opponent_masks,actor_index,
                              world_index,*,transforms=None,background=None,donor_indices=None):
    """Explicit layers: empty scene -> opponent at world time -> actor at 1x.

    Does NOT pretend to synthesize actor pixels hidden by the source-time puncher.
    `transforms` maps source frame index -> actor-current-camera homography.
    """
    h,w=frames[actor_index].shape[:2]
    if background is None:
        background=build_background(frames,actor_masks,opponent_masks,actor_index,
                                    transforms=transforms,donor_indices=donor_indices)
    H=(np.eye(3) if world_index==actor_index else
       (transforms.get(world_index) if transforms is not None else
        estimate_background_transform(frames[world_index],frames[actor_index],
                   binary(actor_masks[world_index])|binary(opponent_masks[world_index]),
                   binary(actor_masks[actor_index])|binary(opponent_masks[actor_index]))))
    if H is None:
        raise ValueError('Camera registration failed: cannot safely layer these times')
    world_person=_warp_rgb(frames[world_index],H,(h,w))
    world_matte=_warp_mask(opponent_masks[world_index],H,(h,w))
    # Do not show an old actor silhouette in the world: only transfer opponent.
    world_matte &= ~_warp_mask(actor_masks[world_index],H,(h,w))
    live_mask=binary(actor_masks[actor_index])>0
    scene=background.image.copy()
    scene=_composite(scene,world_person,world_matte)
    output=_composite(scene,frames[actor_index],live_mask)
    # Unobserved scenery MUST be counted, not silently claimed as reconstructed.
    unknown_exposed=(~(background.known|background.estimated))&(~world_matte)&(~live_mask)
    return {'image':output,'background':background.image,'background_known':background.known,
            'slowed_opponent':world_person,'opponent_mask':world_matte,
            'live_actor':frames[actor_index],'actor_mask':live_mask,
            'unknown_exposed':unknown_exposed,
            'background_inpainted_pixels':int(background.estimated.sum()),
            'unknown_pixels':int(np.count_nonzero(unknown_exposed)),
            'background_coverage':background.confidence}
