"""Keep world-anchored snapshots as the subject moves into new positions."""
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Echo:
    frame: np.ndarray
    mask: np.ndarray
    inverse_pose: np.ndarray
    time: float
    serial: int
    silhouette: np.ndarray
    fill: np.ndarray | None = None


class EchoTrail:
    def __init__(self, count, persistent=False, min_interval=0.0):
        self.count = count
        self.persistent = persistent
        self.min_interval = min_interval
        # Persistent mode captures a deliberate series of distinct poses, all
        # retained for the full activation instead of expiring after 2.8 s.
        self.history = deque(maxlen=48 if persistent else 3 * count + 1)
        self.serial = 0

    def clear(self):
        self.history.clear()

    def advance(self, frame, mask, pose, t):
        if not np.any(mask > 100):
            return
        # Work at a bounded resolution so portrait and landscape clips use
        # the same proportion-of-body thresholds at comparable cost.
        height, width = mask.shape
        scale = min(1.0, 384 / max(height, width))
        size = (max(1, round(width*scale)), max(1, round(height*scale)))
        small = cv2.resize(mask, size, interpolation=cv2.INTER_AREA)
        silhouette = cv2.GaussianBlur(small, (3, 3), 0)
        if self.history:
            previous = self.history[-1]
            elapsed = t - previous.time
            if elapsed < (self.min_interval if self.persistent else 0.45 / self.count):
                return
            transform = pose @ previous.inverse_pose
            # Convert the registration into the resized image coordinates.
            resize = np.diag([size[0]/width, size[1]/height, 1.0])
            warp = (resize @ transform @ np.linalg.inv(resize))[:2]
            old = cv2.warpAffine(previous.silhouette, warp, size)
            old_area = float(old.sum())
            new_area = float(silhouette.sum())
            if old_area and new_area:
                moments = [cv2.moments(layer) for layer in (old, silhouette)]
                centers = [np.array([m['m10'], m['m01']])/m['m00'] for m in moments]
                body = max(3, np.sqrt(min(old_area, new_area)/255))
                travel = np.linalg.norm(centers[1]-centers[0])/body
                # A planted actor can change pose while barely moving their
                # center. Subtract a one-pixel tolerance for edge chatter.
                outside = cv2.subtract(silhouette, cv2.dilate(old, None))
                vacated = cv2.subtract(old, cv2.dilate(silhouette, None))
                shape = (float(outside.sum()) + float(vacated.sum()))/(old_area+new_area)
                score = max(travel/(0.04+0.28/self.count),
                            shape/(0.045+0.20/self.count))
                dt = min(0.2, max(0, t-self.observed_at))
                blend = -np.expm1(-dt/0.035)
                self.motion_score += blend*(score-self.motion_score)
                self.observed_at = t
                if score < 1 or self.motion_score < 1:
                    return
        self.motion_score = 0.0
        self.observed_at = t
        self.history.append(Echo(frame, mask, np.linalg.inv(pose), t,
                                 self.serial, silhouette))
        self.serial += 1

    def visible(self, current, pose, t):
        height, width = current.shape
        lifetime = float("inf") if self.persistent else 2.8
        candidates = [echo for echo in self.history if 0 < t-echo.time < lifetime]
        # Fixed chronological order keeps pose identities stable between captures.
        visible = []
        for echo in reversed(candidates):
            warp = (pose @ echo.inverse_pose)[:2]
            projected = cv2.warpAffine(echo.mask, warp, (width,height))
            exposed = cv2.subtract(projected,current)
            area = projected.sum()
            if not area or exposed.sum() < max(4*255, 0.04*area):
                continue
            age = t-echo.time
            attack = min(1, age/0.09)
            if self.persistent:
                # Never release a captured pose solely because time has passed.
                # Opacity stays lower than the live actor to preserve readability.
                strength = 0.72 * attack**2 * (3-2*attack)
            else:
                release = np.clip((age-0.24)/(lifetime-0.24), 0, 1)
                strength = 0.83 * attack**2 * (3-2*attack) * (1-release**2*(3-2*release))
                strength *= min(1., (self.count-len(visible))/2)
            if strength < 0.01:
                continue
            visible.append((echo,warp,exposed,strength))
            if not self.persistent and len(visible) == self.count:
                break
        return visible
