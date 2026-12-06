"""Keep world-anchored snapshots as the subject moves into new positions."""
from collections import deque
from dataclasses import dataclass
from functools import cached_property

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

    @cached_property
    def center_world(self):
        m = cv2.moments(self.mask)
        return self.inverse_pose @ [m["m10"] / m["m00"], m["m01"] / m["m00"], 1]


class EchoTrail:
    def __init__(self, count, persistent=False, min_interval=0.0):
        self.count = count
        self.persistent = persistent
        self.min_interval = min_interval
        # Persistent mode captures a deliberate series of distinct poses, all
        # retained for the full activation instead of expiring after 2.8 s.
        self.history = deque(maxlen=48 if persistent else 3 * count + 1)
        self.serial = 0
        self.target_world = None

    def clear(self):
        self.history.clear()
        self.target_world = None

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
                # The number-of-ghosts control is a CAP, not a sensitivity
                # control. In persistent activation mode, raising the cap from
                # 8 to 16 must not turn minor silhouette jitter into new ghosts.
                sensitivity_count = 8 if self.persistent else self.count
                score = max(travel/(0.04+0.28/sensitivity_count),
                            shape/(0.045+0.20/sensitivity_count))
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

    def visible(self, current, pose, t, collapse=0.0, ending_mode="converge", *, collapse_target=None, rapid=False):
        """Project saved poses. Anime mode releases them in place, oldest first.

        Converge mode normally preserves the legacy behavior. With an explicit
        final collapse_target, it holds the oldest ghosts, then sends the
        farthest pose first toward that frozen actor position. The target is
        expressed in world coordinates and moves only with the camera pose.
        """
        if ending_mode not in {"anime", "converge"}:
            raise ValueError("Unknown ghost ending mode")
        if collapse >= 1:
            return []
        height, width = current.shape
        lifetime = float("inf") if self.persistent else 2.8
        candidates = [echo for echo in self.history if 0 < t-echo.time < lifetime]
        # Fixed chronological order keeps pose identities stable between captures.
        visible = []
        if candidates and (self.persistent or collapse):
            m = cv2.moments(current)
            if m["m00"]:
                self.target_world = np.linalg.solve(pose, [m["m10"] / m["m00"], m["m01"] / m["m00"], 1])
            elif self.target_world is None:
                self.target_world = candidates[-1].center_world
        use_final_target = (ending_mode == "converge" and collapse_target is not None)
        if use_final_target:
            final_world = np.asarray(collapse_target, dtype=np.float64).reshape(-1)
            if final_world.size not in (2, 3) or not np.all(np.isfinite(final_world)):
                raise ValueError('Collapse target must be a finite world-space point.')
            final_world = np.array([final_world[0], final_world[1], 1.], dtype=np.float64)
            target = (pose @ final_world)[:2]
            # Rank by actual distance rather than capture order: the first
            # departing ghost is the one visually farthest behind the actor.
            # Stable serial-number ties make the sequence reproducible.
            ranked = sorted(candidates,
                            key=lambda e: (-float(np.linalg.norm((pose @ e.center_world)[:2] - target)), e.serial))
            collapse_rank = {echo.serial: rank for rank, echo in enumerate(ranked)}
        elif collapse and candidates and ending_mode == "converge":
            target = (pose @ self.target_world)[:2]
            stagger = 0.38 if len(candidates) > 1 else 0.0
            delay_step = stagger / max(1, len(candidates) - 1)
        for index in reversed(range(len(candidates))):
            echo = candidates[index]
            warp = (pose @ echo.inverse_pose)[:2]
            release_gain = 1.0
            if collapse and ending_mode == "anime":
                # Brief hold, then a rapid staggered dissolve from oldest to
                # newest. Unlike convergence, the transform never moves or
                # shrinks the stored pose. Rank is fixed by capture order.
                fade_start = 0.14 + 0.60 * index / max(1, len(candidates) - 1)
                fade_progress = float(np.clip((collapse - fade_start) / 0.24, 0, 1))
                smooth = fade_progress**2 * (3 - 2 * fade_progress)
                release_gain = 1.0 - smooth
                if release_gain < 0.01:
                    continue
            if collapse and use_final_target:
                # Move one ghost at a time, farthest first. Each copy returns
                # to the FINAL actor position rather than chasing a moving target.
                n = len(candidates)
                delay = collapse_rank[echo.serial] / max(1, n - 1) * .32 if rapid else collapse_rank[echo.serial] / n
                duration = .68 if rapid else 1 / n
                flight = float(np.clip((collapse - delay) / duration, 0, 1))
                if flight >= 1:
                    continue
                travel = flight * flight * flight * (10.0 + flight * (-15.0 + 6.0 * flight))
                scale = 1.0 - .88 * travel  # contract into the last actor pose
                center = (pose @ echo.center_world)[:2]
                # Scale the full affine transform, then reposition its center
                # along the path from the captured silhouette to the target.
                warp *= scale
                warp[:, 2] += (1 - travel - scale) * center + travel * target
                # Keep color strong until it reaches the actor. Only the last
                # 15% of flight fades, so it never disappears before moving.
                finish = float(np.clip((flight - .85) / .15, 0, 1))
                release_gain = 1.0 - finish * finish * (3 - 2 * finish)
            elif collapse and ending_mode == "converge":
                # Legacy converge without a final target remains unchanged for
                # older callers and the other video-processing modes.
                flight = max(0.0, (collapse - index * delay_step) / (1 - stagger))
                if flight >= 1:
                    continue
                travel = flight ** 2
                scale = 1 - (max(0.0, flight - 0.75) / 0.25) ** 2
                center = (pose @ echo.center_world)[:2]
                warp *= scale
                warp[:, 2] += (1 - scale) * center + travel * (target - center)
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
                strength = 0.78 * attack**2 * (3-2*attack)
            else:
                release = np.clip((age-0.24)/(lifetime-0.24), 0, 1)
                strength = 0.83 * attack**2 * (3-2*attack) * (1-release**2*(3-2*release))
                strength *= min(1., (self.count-len(visible))/2)
            strength *= release_gain
            if strength < 0.01:
                continue
            visible.append((echo,warp,exposed,strength))
            if not self.persistent and len(visible) == self.count:
                break
        return visible
