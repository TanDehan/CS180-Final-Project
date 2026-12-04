"""Visual treatments used by the two intentionally distinct video modes.

Activation: adaptive lime scenery / ORIGINAL-COLOR live subject and a fixed crop.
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

# Display-only digital zoom. It is fixed at the FRAME center; no subject tracking.
# Set to 1.0 to remove the activation zoom entirely.
ACTIVATION_ZOOM = 1.12

# Superspeed streak retraction timing (seconds) and acceleration shape.
# Smaller contraction durations -> a quicker final pull-in.
STREAK_IDLE_HOLD_SECONDS = 0.16
STREAK_IDLE_CONTRACT_SECONDS = 0.34
STREAK_END_LEAD_SECONDS = 0.45
STREAK_END_CONTRACT_SECONDS = 0.40
STREAK_ACCELERATION_POWER = 2.0
# Start a diffuse streak at the first meaningful body or limb movement.
STREAK_START_DISPLACEMENT_PX = 2.0


def _ramp(luma: np.ndarray, stops: tuple) -> np.ndarray:
    out = np.empty((*luma.shape, 3), dtype=np.float32)
    for c in range(3):
        out[:, :, c] = np.interp(luma, [p for p, _ in stops], [v[c] for _, v in stops])
    return out


def lime_mint_grade(frame: np.ndarray, subject_alpha: np.ndarray, amount: float) -> np.ndarray:
    """Apply the adaptive lime scene grade, leaving the live subject ungraded.

    The historical function name is retained for compatibility. The moving
    person must keep their source colors (skin, clothing and shading); only
    scenery is graded. The soft subject matte makes the boundary natural,
    and the final compositor restores the original subject again on top of
    the colored, persistent afterimages.
    """
    amount = float(np.clip(amount, 0, 1))
    src = frame.astype(np.float32)
    if amount <= 0:
        return src
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    tiny = cv2.resize(gray, (max(12, frame.shape[1] // 4), max(12, frame.shape[0] // 4)))
    low, high = np.percentile(tiny, (4, 97))
    high = max(low + 35, high)
    level = np.clip((gray - low) / (high - low), 0, 1)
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


class FixedZoom:
    """A constant, center-of-frame digital crop for activation output.

    No subject coordinates, masks, or temporal state are consulted. The entire
    crop stays within the source image, so there are no stretched borders.
    """
    def __init__(self, width: int, height: int, zoom: float = ACTIVATION_ZOOM):
        if zoom < 1:
            raise ValueError("Digital zoom must be at least 1x")
        self.w, self.h, self.zoom = width, height, float(zoom)

    def matrix(self) -> np.ndarray:
        """Return the same transform for every frame (no panning/tracking)."""
        return np.float32([[self.zoom, 0, (1-self.zoom) * self.w / 2],
                           [0, self.zoom, (1-self.zoom) * self.h / 2]])


def crop_frame(frame: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Enlarge only a real source crop; do not pad or stretch nonexistent edges."""
    h, w = frame.shape[:2]
    zoom = float(matrix[0, 0])
    if zoom < 1:
        raise ValueError("Digital zoom must be at least 1x")
    crop_w = int(np.clip(round(w / zoom), 1, w))
    crop_h = int(np.clip(round(h / zoom), 1, h))
    cx = (w / 2 - float(matrix[0, 2])) / zoom
    cy = (h / 2 - float(matrix[1, 2])) / zoom
    x0 = int(np.clip(round(cx - crop_w / 2), 0, w - crop_w))
    y0 = int(np.clip(round(cy - crop_h / 2), 0, h - crop_h))
    crop = frame[y0:y0 + crop_h, x0:x0 + crop_w]
    return cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)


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
        self.previous_mask = None
        self.previous_pose = None
        self.limb_segments = deque(maxlen=44)

    def clear(self):
        self.history.clear()
        self.last_motion_at = None
        self.latest = None
        self.previous_mask = None
        self.previous_pose = None
        self.limb_segments.clear()

    def belongs_to(self, mask: np.ndarray, pose: np.ndarray) -> bool:
        """Whether an early motion seed corresponds to the newly confirmed actor.

        Keep the first frames of a punch when person detection locks on late,
        but discard an unrelated early-moving object elsewhere in the image.
        """
        if self.previous_mask is None or self.previous_pose is None:
            return False
        h, w = mask.shape
        projection = (pose @ np.linalg.inv(self.previous_pose))[:2]
        prior = cv2.warpAffine(self.previous_mask, projection, (w, h),
                               flags=cv2.INTER_NEAREST) > 115
        current = mask > 115
        a, b = int(prior.sum()), int(current.sum())
        if min(a,b) < 20:
            return False
        if np.count_nonzero(prior & current) / min(a,b) >= 0.08:
            return True
        prev_y, prev_x = np.where(prior)
        curr_y, curr_x = np.where(current)
        distance = np.hypot(prev_x.mean()-curr_x.mean(), prev_y.mean()-curr_y.mean())
        body = max(np.ptp(curr_x), np.ptp(curr_y), 12)
        return distance < body * 0.40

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
        # A punch can move an arm significantly while the torso centroid is
        # nearly stationary. Detect the new/vacated silhouette regions and
        # seed a directional limb streak at the FIRST distinct pose change.
        # This path only uses shape changes, never recognizable limb cutouts.
        clean = np.uint8(mask > 115) * 255
        if self.previous_mask is not None and self.previous_pose is not None:
            h, w = clean.shape
            transform = (pose @ np.linalg.inv(self.previous_pose))[:2]
            older = cv2.warpAffine(self.previous_mask, transform, (w, h),
                                   flags=cv2.INTER_NEAREST)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            new_pixels = (clean > 0) & (cv2.dilate(older, kernel) == 0)
            old_pixels = (older > 0) & (cv2.dilate(clean, kernel) == 0)
            min_change = max(12, int(np.count_nonzero(clean) * 0.009))
            if min(np.count_nonzero(new_pixels), np.count_nonzero(old_pixels)) >= min_change:
                oy, ox = np.where(old_pixels)
                ny, nx = np.where(new_pixels)
                start = np.array([float(ox.mean()), float(oy.mean()), 1.])
                finish = np.array([float(nx.mean()), float(ny.mean()), 1.])
                if np.linalg.norm(start[:2] - finish[:2]) > max(2.0, (x1-x0)*0.04):
                    start_world = np.linalg.solve(pose, start)
                    end_world = np.linalg.solve(pose, finish)
                    self.limb_segments.append((time, start_world, end_world,
                                               point.colors.copy(), point.height, point.width))
                    self.last_motion_at = time
        self.previous_mask = clean
        self.previous_pose = pose.copy()
        self.history.append(point)
        self.latest=point
        while self.history and time-self.history[0].time>self.max_age:
            self.history.popleft()
        while self.limb_segments and time-self.limb_segments[0][0] > self.max_age:
            self.limb_segments.popleft()

    def render(self, shape: tuple, pose: np.ndarray, time: float,
               end_time: float | None = None) -> tuple[np.ndarray, np.ndarray, float]:
        h,w=shape[:2]
        zero=np.zeros((h,w,3),np.float32)
        if len(self.history)<2 and not self.limb_segments:
            return zero, np.zeros((h,w),np.float32), 0.
        pts=list(self.history)
        now=pts[-1]
        if self.last_motion_at is None:
            self.last_motion_at=time
        idle=max(0.,time-self.last_motion_at)
        # Collapse accelerates when the actor finishes moving; also ensure the
        # effect retracts by the end of a clip rather than abruptly cutting.
        idle_phase=np.clip((idle-STREAK_IDLE_HOLD_SECONDS)/STREAK_IDLE_CONTRACT_SECONDS,0,1)
        # Finish contraction slightly before the last displayed frame.
        end_phase=(np.clip((time-(end_time-STREAK_END_LEAD_SECONDS))/STREAK_END_CONTRACT_SECONDS,0,1)
                   if end_time is not None else 0.)
        collapse=max(idle_phase**STREAK_ACCELERATION_POWER, end_phase**STREAK_ACCELERATION_POWER)
        contraction=(1-collapse)
        points=[]
        for sample in pts:
            world=now.world+(sample.world-now.world)*contraction
            p=(pose@world)[:2]
            points.append(np.asarray(p,np.float32))
        body_moving = (len(points) >= 2 and
                       np.max(np.linalg.norm(np.diff(points, axis=0), axis=1)) >= STREAK_START_DISPLACEMENT_PX)
        if not body_moving and not self.limb_segments:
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
        # Limb motion starts showing immediately (including punches where the
        # torso barely translates). Blend it into the same diffuse ribbon.
        for stamp, start, end, colors, body_h, body_w in self.limb_segments:
            if stamp > time or time-stamp > self.max_age:
                continue
            a = (pose @ (now.world + (start-now.world)*contraction))[:2]
            b = (pose @ (now.world + (end-now.world)*contraction))[:2]
            if np.linalg.norm(a-b) < 1.0:
                continue
            age = np.clip((time-stamp)/self.max_age, 0, 1)
            thickness = max(5, int(min(body_h*.24, max(body_w*.70, 7))))
            for zone, offset in enumerate((-0.18, 0, 0.18)):
                off = body_h * offset
                aa = (round(float(a[0])), round(float(a[1]+off)))
                bb = (round(float(b[0])), round(float(b[1]+off)))
                color = tuple(int(np.clip(v,0,255)) for v in colors[zone])
                cv2.line(pigment, aa, bb, color, thickness, cv2.LINE_AA)
                cv2.line(coverage, aa, bb, round(255 * (1-age*.65)), thickness, cv2.LINE_AA)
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
