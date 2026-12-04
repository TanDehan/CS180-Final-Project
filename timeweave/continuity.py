"""Adjacent-frame correspondence for live occlusion and short motion trails."""
from dataclasses import dataclass

import cv2
import numpy as np


class FramePair:
    """All coordinates below are on a bounded working grid."""
    def __init__(self, previous, current):
        h, w = current.shape[:2]
        scale = min(1., 480/max(h, w))
        self.size = (max(1, round(w*scale)), max(1, round(h*scale)))
        self.full_size = (w, h)
        a, b = [cv2.cvtColor(cv2.resize(f, self.size, interpolation=cv2.INTER_AREA),
                             cv2.COLOR_BGR2GRAY) for f in (previous, current)]
        y, x = np.indices(a.shape, dtype=np.float32)
        self.grid = np.dstack((x, y))
        if min(self.size) >= 32:
            tracker = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
            tracker.setFinestScale(0)
            fwd, back = [tracker.calc(i,j,None) for i,j in ((a,b),(b,a))]
        else:
            fwd, back = [cv2.calcOpticalFlowFarneback(i,j,None,.5,3,15,3,5,1.2,0)
                         for i,j in ((a,b),(b,a))]
        self.next = self.grid + fwd
        self.prev = self.grid + back
        self.valid_next = self.check(a, b, self.next, back, fwd)
        self.valid_prev = self.check(b, a, self.prev, fwd, back)

    @staticmethod
    def check(src, dst, coords, reverse, flow):
        match = cv2.remap(dst, coords, None, cv2.INTER_LINEAR)
        cycle = flow + cv2.remap(reverse, coords, None, cv2.INTER_LINEAR)
        x, y = coords[:,:,0], coords[:,:,1]
        return ((np.linalg.norm(cycle, axis=2) < 1.6) &
                (cv2.absdiff(src, match) < 25) & (x>=0) & (x<dst.shape[1]-1) &
                (y>=0) & (y<dst.shape[0]-1))

    def transport(self, mask, from_next=False):
        small = cv2.resize(mask, self.size, interpolation=cv2.INTER_AREA)
        coords, valid = ((self.next, self.valid_next) if from_next else
                         (self.prev, self.valid_prev))
        moved = cv2.remap(small, coords, None, cv2.INTER_LINEAR)
        return cv2.resize(moved * valid, self.full_size)

    def swept_mask(self, previous, current, camera):
        # Trace only pixels that belong to the subject at BOTH endpoints.
        a,b = [cv2.resize(m,self.size,interpolation=cv2.INTER_AREA) for m in (previous,current)]
        matched = cv2.remap(b,self.next,None,cv2.INTER_LINEAR)
        scale = np.diag([self.size[0]/self.full_size[0],self.size[1]/self.full_size[1],1])
        origin = cv2.transform(self.grid,(scale @ camera @ np.linalg.inv(scale))[:2])
        shift = self.next-origin
        distance = np.linalg.norm(shift,axis=2)
        # Local thickness controls interpolation density. Reject implausibly
        # long correspondences, especially near thin extremities.
        radius = cv2.distanceTransform(np.uint8(a>100),cv2.DIST_L2,3)
        good = (self.valid_next & (a>150) & (matched>150) & (distance>1.5)
                & (distance < 8+6*radius))
        fill = np.zeros_like(a)
        if good.any():
            start, delta = origin[good], shift[good]
            steps = int(np.clip(np.ceil(np.max(distance[good]/np.maximum(1,radius[good]))),2,12))
            for k in range(1,steps):
                xy = np.rint(start + (k/steps)*delta).astype(int)
                x,y = xy.T
                inside = (x>=0)&(x<self.size[0])&(y>=0)&(y<self.size[1])
                fill[y[inside],x[inside]] = 255
        return cv2.resize(fill,self.full_size)


def live_protection(alpha, past, future):
    # Two independently transported masks can restore a missing limb. One
    # neighbor alone gets limited influence where current evidence is weak.
    protection = alpha.copy()
    if past is not None and future is not None:
        protection = np.maximum(protection,np.minimum(past,future))
    for neighbor in (past,future):
        if neighbor is not None:
            nearby = cv2.dilate(alpha,np.ones((5,5),np.uint8))
            protection = np.maximum(protection,np.minimum(neighbor,nearby))
    return np.uint8(np.clip(protection.astype(np.float32)*255/210,0,255))


@dataclass
class PendingFrame:
    frame: np.ndarray
    background: np.ndarray
    motion: np.ndarray
    capture: np.ndarray
    alpha: np.ndarray
    past: np.ndarray | None
    ghosts: np.ndarray
    result: np.ndarray
    details: dict
    raw: np.ndarray | None = None
    live_frame: np.ndarray | None = None
    view_matrix: np.ndarray | None = None

    def write(self, writer, stages, future):
        protection = live_protection(self.alpha,self.past,future)
        weight = protection[:,:,None].astype(np.float32)/255
        live = self.frame if self.live_frame is None else self.live_frame
        composite = np.uint8(np.clip(self.result + weight*(live-self.result),0,255))
        # Fixed digital zoom is a display-space effect. Masks, flow and source
        # inspection remain in original camera coordinates.
        if self.view_matrix is not None:
            from .effects import crop_frame
            composite = crop_frame(composite, self.view_matrix)
        writer.send(composite)
        stages.write(self.frame,self.background,self.motion,self.capture,
                     self.ghosts*(1-weight),composite,self.details,protection,self.raw)
