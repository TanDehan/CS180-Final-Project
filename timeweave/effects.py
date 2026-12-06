"""Visual treatments used by the two intentionally distinct video modes.

Activation: optional deep-green scenery / original-color subject; static or tracking camera.
Superspeed: one diffuse, original-color motion ribbon (never silhouette copies).
Both operate on CPU with OpenCV and on the existing 640px working frames.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np


def _bgr(hex_color: str) -> np.ndarray:
    """RGB hex design anchor -> floating-point OpenCV BGR."""
    return np.array([int(hex_color[i:i+2], 16) for i in (5, 3, 1)], np.float32)


SHADOW = _bgr('#052716')
DARK_GREEN = _bgr('#14682E')
LIME = _bgr('#2DFF3B')
MINT = _bgr('#3EF5C1')
AQUA = _bgr('#73FFE6')


def _ramp(luma: np.ndarray, stops: tuple) -> np.ndarray:
    out = np.empty((*luma.shape, 3), dtype=np.float32)
    for c in range(3):
        out[:, :, c] = np.interp(luma, [p for p, _ in stops], [v[c] for _, v in stops])
    return out


def lime_mint_grade(frame: np.ndarray, subject_alpha: np.ndarray, amount: float, palette="classic") -> np.ndarray:
    """Apply the adaptive lime scene grade, leaving the live subject ungraded.

    The historical function name is retained for compatibility. The moving
    person must keep their source colors (skin, clothing and shading); only
    scenery is graded. The soft subject matte makes the boundary natural,
    and the final compositor restores the original subject again on top of
    the colored, persistent afterimages.
    """
    if palette not in {"classic", "cinematic"}:
        raise ValueError("Unknown grading palette")
    amount = float(np.clip(amount, 0, 1))
    src = frame.astype(np.float32)
    if amount <= 0:
        return src
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    tiny = cv2.resize(gray, (max(12, frame.shape[1] // 4), max(12, frame.shape[0] // 4)))
    low, high = np.percentile(tiny, (4, 97))
    high = max(low + 35, high)
    level = np.clip((gray - low) / (high - low), 0, 1)
    if palette == "cinematic":
        # Preserve luminance and shadows while reducing the neon wall's
        # dominance. These are artistic grade anchors, not an exact anime LUT.
        scenery = _ramp(level, ((0, _bgr('#071C17')),
                                (0.30, _bgr('#164C2A')),
                                (0.70, _bgr('#399F38')),
                                (1, _bgr('#A1DB55'))))
    else:
        scenery = _ramp(level, ((0, SHADOW), (0.29, DARK_GREEN),
                                (0.67, _bgr('#24B82F')), (1, LIME)))
    # Retain scene texture: lime grading should not flatten highlights,
    # dark surfaces, or the scene's edges.
    detail = gray - cv2.GaussianBlur(gray, (0, 0), 2.2)
    scenery = np.clip(scenery + detail[:, :, None] * 0.47, 0, 255)
    # Feather just the cutout edge; inside the detected actor, source BGR
    # pixels are untouched, even at maximum activation intensity.
    matte = cv2.GaussianBlur(subject_alpha.astype(np.float32) / 255., (5, 5), 0.8)
    background_grade = src + amount * (scenery - src)
    return np.clip(background_grade * (1 - matte[:, :, None]) +
                   src * matte[:, :, None], 0, 255)


class FollowCamera:
    """Subtle stabilized zoom; applied to the completed activation frame only."""
    def __init__(self, width: int, height: int, zoom: float = 1.12):
        self.w, self.h = width, height
        self.zoom = zoom
        self.center = None

    def reset(self):
        self.center = None

    def matrix(self, alpha: np.ndarray) -> np.ndarray:
        ys, xs = np.where(alpha > 100)
        if xs.size > 80:
            measured = np.array([np.median(xs), np.median(ys)], np.float64)
            if self.center is None:
                self.center = measured
            else:
                # Smooth abrupt matte fluctuations, not merely frame timing.
                self.center += 0.16 * (measured - self.center)
        if self.center is None:
            self.center = np.array([self.w / 2, self.h / 2], np.float64)
        cx, cy = self.center

        # Keep the camera crop inside the original frame.
        half_w = self.w / (2 * self.zoom)
        half_h = self.h / (2 * self.zoom)

        cx = np.clip(cx, half_w, self.w - half_w)
        cy = np.clip(cy, half_h, self.h - half_h)

        return np.float32([
            [self.zoom, 0, self.w / 2 - self.zoom * cx],
            [0, self.zoom, self.h / 2 - self.zoom * cy]
        ])


def follow_frame(frame: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return cv2.warpAffine(
        frame,
        matrix,
        (frame.shape[1], frame.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE
    )
    

@dataclass
class StreakPoint:
    time: float
    world: np.ndarray
    height: float
    width: float
    colors: np.ndarray      # top/middle/lower original BGR hues


class SpeedStreak:
    """One soft directional color streak made from subject colors, not pose cutouts.

    Samples colors from broad vertical bands of the moving subject, renders
    connected ribbons along the WORLD-STABILIZED centroid path, and blurs the
    entire result to intentionally remove distinguishable faces and limbs.
    """
    def __init__(self, max_age: float = 1.0):
        self.max_age = max_age
        self.history: deque[StreakPoint] = deque(maxlen=44)
        self.last_motion_at = None
        self.latest = None

    def clear(self):
        self.history.clear()
        self.last_motion_at = None
        self.latest = None

    def advance(self, frame: np.ndarray, mask: np.ndarray, pose: np.ndarray, time: float):
        yy, xx = np.where(mask > 115)
        if len(xx) < 55:
            return
        x0, x1, y0, y1 = xx.min(), xx.max(), yy.min(), yy.max()
        center = np.array([float(xx.mean()), float(yy.mean()), 1.], np.float64)
        world = np.linalg.solve(pose, center)
        if self.latest is not None:
            prev = self.latest.world
            moved = np.linalg.norm(world[:2] - prev[:2])
            if moved > max(1.8, (x1-x0) * 0.055):
                self.last_motion_at = time
        else:
            self.last_motion_at = time
        colors=[]
        for lo, hi in ((0, 0.35), (0.35, 0.69), (0.69, 1.01)):
            band = np.zeros(mask.shape, np.uint8)
            a = int(y0 + (y1 - y0) * lo)
            b = min(mask.shape[0], int(y0 + (y1-y0) * hi) + 1)
            band[a:b] = mask[a:b]
            if np.count_nonzero(band > 100) < 10:
                band = mask
            colors.append(cv2.mean(frame, mask=np.uint8(band>100))[:3])
        point=StreakPoint(time,world,float(y1-y0),float(x1-x0),np.asarray(colors,np.float32))
        self.history.append(point)
        self.latest=point
        while self.history and time-self.history[0].time>self.max_age:
            self.history.popleft()

    def render(self, shape: tuple, pose: np.ndarray, time: float,
               end_time: float | None = None) -> tuple[np.ndarray, np.ndarray, float]:
        h,w=shape[:2]
        zero=np.zeros((h,w,3),np.float32)
        if len(self.history)<2:
            return zero, np.zeros((h,w),np.float32), 0.
        pts=list(self.history)
        now=pts[-1]
        if self.last_motion_at is None:
            self.last_motion_at=time
        idle=max(0.,time-self.last_motion_at)
        # Collapse accelerates when the actor finishes moving; also ensure the
        # effect retracts by the end of a clip rather than abruptly cutting.
        idle_phase=np.clip((idle-0.16)/0.34,0,1)
        # Finish contraction slightly before the last displayed frame.
        end_phase=(np.clip((time-(end_time-0.45))/0.40,0,1)
                   if end_time is not None else 0.)
        collapse=max(idle_phase**2, end_phase**2)
        contraction=(1-collapse)
        points=[]
        for sample in pts:
            world=now.world+(sample.world-now.world)*contraction
            p=(pose@world)[:2]
            points.append(np.asarray(p,np.float32))
        if np.max(np.linalg.norm(np.diff(points,axis=0),axis=1))<0.65:
            return zero,np.zeros((h,w),np.float32),collapse
        pigment=np.zeros((h,w,3),np.uint8)
        coverage=np.zeros((h,w),np.uint8)
        # Three color zones blend into a single diffuse ribbon after Gaussian
        # filtering. This keeps colors related to the subject's actual outfit.
        for i in range(1,len(pts)):
            a,b=points[i-1],points[i]
            distance=float(np.linalg.norm(b-a))
            if distance<0.6: continue
            age=np.clip((time-pts[i-1].time)/self.max_age,0,1)
            light=0.42+0.58*(1-age)
            body_h=max(10,0.5*(pts[i].height+pts[i-1].height))
            body_w=max(9,0.5*(pts[i].width+pts[i-1].width))
            thickness=max(5,int(min(body_h*.26,max(body_w*.75,7))))
            for zone,offset in enumerate((-0.25,0,0.26)):
                offset_y=body_h*offset
                aa=(int(round(a[0])),int(round(a[1]+offset_y)))
                bb=(int(round(b[0])),int(round(b[1]+offset_y)))
                color=tuple(int(np.clip(x,0,255)) for x in (.5*pts[i-1].colors[zone]+.5*pts[i].colors[zone]))
                cv2.line(pigment,aa,bb,color,thickness,cv2.LINE_AA)
                cv2.line(coverage,aa,bb,round(255*light),thickness,cv2.LINE_AA)
        # Suppress high-frequency structure of faces, hands and discrete limbs.
        blur=max(5.,min(18.,now.height*.12))
        pigment=cv2.GaussianBlur(pigment,(0,0),blur).astype(np.float32)
        coverage=cv2.GaussianBlur(coverage,(0,0),blur*0.8).astype(np.float32)/255
        # Normalize RGB by the softness of the ribbon. Without this, blurring
        # colored strokes against black would turn a bright orange shirt into
        # a murky brown ghost even when the source color was vivid.
        pigment=np.clip(pigment/np.maximum(coverage[:,:,None],0.10),0,255)
        coverage=np.clip(coverage*0.72*(1-collapse),0,0.74)
        return pigment,coverage,collapse
