"""Keep world-anchored snapshots as the subject moves into new positions."""
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Echo:
    frame: np.ndarray
    mask: np.ndarray
    center: np.ndarray
    inverse_pose: np.ndarray
    time: float
    serial: int


class EchoTrail:
    def __init__(self, count):
        self.count = count
        self.history = deque(maxlen=3 * count + 1)
        self.serial = 0

    def clear(self):
        self.history.clear()

    def advance(self, frame, mask, pose, t):
        x, y, w, h = cv2.boundingRect(np.uint8(mask > 100))
        if not w:
            return
        center = np.array([x + w/2, y + h/2, 1])
        if self.history:
            previous = self.history[-1]
            old = pose @ previous.inverse_pose @ previous.center
            distance = np.linalg.norm(old[:2] - center[:2])
            if t - previous.time < 0.45 / self.count or distance < max(1.2, max(w*0.43, h*0.17)/self.count):
                return
        self.history.append(Echo(frame, mask, center, np.linalg.inv(pose), t, self.serial))
        self.serial += 1

    def visible(self, current, pose, t):
        height, width = current.shape
        lifetime = 2.8
        candidates = [echo for echo in self.history if 0 < t-echo.time < lifetime]
        # Fixed chronological order keeps the same pose identities between
        # captures. Re-sampling the entire buffer made colors jump on each insert.
        visible = []
        for echo in reversed(candidates):
            warp = (pose @ echo.inverse_pose)[:2]
            projected = cv2.warpAffine(echo.mask, warp, (width,height))
            exposed = cv2.subtract(projected,current)
            area = projected.sum()
            if not area or exposed.sum() < max(4*255, 0.04*area):
                continue
            age = t-echo.time
            strength = 0.83*(1-age/lifetime)**0.65*min(1,age/0.09)
            if strength < 0.04:
                continue
            visible.append((echo,warp,exposed,strength))
            if len(visible) == self.count:
                break
        # Ease the oldest layers down as newer layers take their places.
        return [(echo, warp, mask, strength * min(1, (self.count-rank)/2))
                for rank, (echo, warp, mask, strength) in enumerate(visible)]
