"""Quick source-timeline action locator (no SAM inference required)."""
import math
import cv2
import numpy as np


def suggest_highlight(source, *, length=5., max_seconds=25., around=None):
    """Return a short source-time range with the most registered frame change.

    Compensation for simple camera translation helps reject camera pans, but
    this is a *suggestion*, not a semantic action classifier. Users can trim.
    """
    cap=cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise ValueError('Cannot inspect source video for action highlights.')
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps < 1 or fps>240:
            fps=24.
        duration=cap.get(cv2.CAP_PROP_FRAME_COUNT)/fps
        if not math.isfinite(duration) or duration <= 0:
            duration=max_seconds
        duration=min(duration,max_seconds)
        if duration<=length:
            return 0.,duration
        step=max(1,round(fps / 4))
        scores=[]
        previous=None
        index=0
        while index/fps < duration:
            ok,frame=cap.read()
            if not ok:
                break
            if index % step == 0:
                gray=cv2.cvtColor(cv2.resize(frame,(160,90)),cv2.COLOR_BGR2GRAY).astype(np.float32)
                if previous is None:
                    motion=0.
                else:
                    # Do not mistake a simple pan for a fast-moving actor.
                    shift,_=cv2.phaseCorrelate(previous,gray)
                    dx,dy=shift
                    if not np.isfinite([dx,dy]).all() or abs(dx)>40 or abs(dy)>25:
                        dx=dy=0
                    matrix=np.float32([[1,0,dx],[0,1,dy]])
                    registered=cv2.warpAffine(previous,matrix,(160,90),borderMode=cv2.BORDER_REPLICATE)
                    delta=cv2.absdiff(gray,registered)
                    motion=float(np.mean(np.minimum(100,delta)))
                scores.append((index/fps,motion))
                previous=gray
            index+=1
        if not scores:
            return 0.,min(length,duration)
        sample_times=np.array([p[0] for p in scores])
        samples=np.array([p[1] for p in scores])
        candidates=np.arange(0,max(.01,duration-length)+.001,.25)
        best_start=0.
        best_score=float('-inf')
        for start in candidates:
            # If a user selected someone, the chosen frame must be within the
            # beginning of the excerpt so SAM can track forward from there.
            if around is not None and not start <= around <= start + min(1.,length*.25):
                continue
            in_window=(sample_times>=start)&(sample_times<start+length)
            score=float(samples[in_window].mean()) if in_window.any() else 0.
            if score>best_score:
                best_score,best_start=score,float(start)
        if best_score == float('-inf'):
            best_start=max(0.,min(duration-length,float(around or 0)-.4))
        return float(best_start),float(min(duration,best_start+length))
    finally:
        cap.release()
