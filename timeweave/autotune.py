"""Conservative, optional speed suggestions from a selected source interval.
Not a learned aesthetic optimizer; the user's manual settings remain authoritative.
"""
import math
import cv2
import numpy as np
from .independent import superspeed_indices


def recommend_speeds(span, fps, motion=None):
    """Motion is camera-compensated normalized point displacement per second."""
    if not math.isfinite(span) or span < .65:
        raise ValueError('Select the subject earlier or choose a longer action.')
    actor = .75 if span < 2.5 else (1.25 if span > 4.2 else 1.)
    # Preserve quick action detail. Never increase speed solely on weak tracks.
    if motion is not None and motion > .35:
        actor = min(actor, 1.)
    world = round(actor / 10., 3)
    # Aim for a visible ~0.9–1.4 s replay, maintaining a clear speed contrast.
    target = min(1.4, max(.9, span / 3.))
    fast = float(np.clip(round(span / target * 4) / 4, 1.5, 5.))
    fast = max(fast, actor + .5)
    n = max(1, round(span * fps))
    samples = superspeed_indices(0, n, fps, fast)
    return {'actor_speed':actor, 'world_speed':world, 'superspeed':fast,
            'estimated_replay_seconds':len(samples)/fps,
            'estimated_action_seconds':span, 'motion_estimate':motion,
            'warning': ('Limited reliable point tracking; recommendation uses duration only.' if motion is None else None)}


def analyze_speeds(source, points, seed_time, *, quick=False):
    """Track clicked primary points at ~8 Hz; subtract median scene flow.
    No SAM pass or model downloads. Weak estimates deliberately fall back to duration.
    """
    cap = cv2.VideoCapture(str(source))
    try:
        if not cap.isOpened(): raise ValueError('Cannot read video for speed analysis.')
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or not 1 <= fps <= 240: fps = 24.
        duration = min(25., cap.get(cv2.CAP_PROP_FRAME_COUNT)/fps)
        if not math.isfinite(duration) or duration <= 0: raise ValueError('Cannot determine source duration.')
        start = max(duration*.10, seed_time+.12)
        end = min(duration-1/fps, duration*.88)
        if end-start < .65: raise ValueError('Select the subject earlier or choose a longer action.')
        step = max(1, round(fps/8))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0,round(seed_time*fps)))
        previous = None; tracked = None; motion = []; total = 0
        for idx in range(round(seed_time*fps), math.ceil(end*fps)):
            ok, frame = cap.read()
            if not ok: break
            if (idx-round(seed_time*fps)) % step: continue
            h,w = frame.shape[:2]; scale = min(1., 240/max(h,w))
            gray = cv2.cvtColor(cv2.resize(frame,(max(2,round(w*scale)),max(2,round(h*scale)))),cv2.COLOR_BGR2GRAY)
            h,w=gray.shape; diag=math.hypot(w,h)
            if previous is None:
                roi = np.zeros_like(gray)
                for p in points:
                    if p['label']==1: cv2.circle(roi,(round(p['x']*(w-1)),round(p['y']*(h-1))),max(5,round(diag*.06)),255,-1)
                tracked=cv2.goodFeaturesToTrack(gray,60,.01,3,mask=roi)
            elif tracked is not None and len(tracked)>=3:
                total+=1
                nxt, status, _=cv2.calcOpticalFlowPyrLK(previous,gray,tracked,None)
                if nxt is None or status is None: tracked=None
                else:
                    back, back_status,_=cv2.calcOpticalFlowPyrLK(gray,previous,nxt,None)
                    if back is None or back_status is None: tracked=None
                    else:
                        valid=(status.ravel()>0)&(back_status.ravel()>0)&(np.linalg.norm((tracked-back).reshape(-1,2),axis=1)<1.5)
                        if valid.sum()>=3:
                            flow=cv2.calcOpticalFlowFarneback(previous,gray,None,.5,3,15,2,5,1.1,0)
                            global_shift=np.median(flow.reshape(-1,2),axis=0)
                            delta=(nxt-tracked).reshape(-1,2)[valid]-global_shift
                            if idx/fps>=start: motion.append(float(np.median(np.linalg.norm(delta,axis=1)))*fps/step/diag)
                            tracked=nxt[valid].reshape(-1,1,2)
                        else: tracked=None
            previous=gray
        estimate=float(np.median(motion)) if len(motion)>=3 and len(motion)>=total*.35 else None
        out=recommend_speeds(end-start,min(fps,12 if quick else 24),estimate)
        out['motion_samples']=len(motion)
        return out
    finally: cap.release()
