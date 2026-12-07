"""Experimental selected-subject activation with a separately timed world.

No hallucinated scenery: masks exclude only the chosen subject, and RANSAC-
registered observations are used to fill its former position. When sufficient
real background isn't visible, the renderer keeps both timelines synchronized.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import math
import os
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np

from .echo import EchoTrail
from .effects import FollowCamera, SpeedStreak, lime_mint_grade
from .motion import camera_step
from .inspection import StageRecorder
from .sam import SAM_RESOLUTIONS, SamTracker
from .stabilized_cutout import StabilizedCutout
from .video import paint_textured_pose

MAX_AFTERIMAGES = 24


@dataclass
class Plate:
    image: np.ndarray
    coverage: float
    missing: np.ndarray


def validate_prompt(points, seed_time=0.0):
    """Accept positive/negative point clicks expressed in normalized coordinates."""
    if not isinstance(points, list) or not 1 <= len(points) <= 16:
        raise ValueError('Select a subject with 1–16 clicks.')
    normalized = []
    for point in points:
        if not isinstance(point, dict) or point.get('label') not in (0, 1):
            raise ValueError('Selection points must have label 0 or 1.')
        x, y = point.get('x'), point.get('y')
        if (not isinstance(x, (float, int)) or not isinstance(y, (float, int)) or
                not math.isfinite(x) or not math.isfinite(y) or
                not 0 <= x <= 1 or not 0 <= y <= 1):
            raise ValueError('Selection coordinates must be between 0 and 1.')
        normalized.append({'x': float(x), 'y': float(y), 'label': int(point['label'])})
    if not any(p['label'] == 1 for p in normalized):
        raise ValueError('Click the primary subject at least once.')
    if not math.isfinite(float(seed_time)) or float(seed_time) < 0:
        raise ValueError('Invalid selection time.')
    return normalized


def prompt_at(points, time, frame):
    h, w = frame.shape[:2]
    return {
        'points': np.asarray([[p['x'] * (w - 1), p['y'] * (h - 1)] for p in points], np.float32),
        'labels': np.asarray([p['label'] for p in points], np.int32),
    }


def read_clip(source, *, quick=True, max_seconds=25):
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise ValueError('Unable to decode input video.')
    try:
        source_fps = cap.get(cv2.CAP_PROP_FPS)
        if not 1 <= source_fps <= 240 or not math.isfinite(source_fps):
            source_fps = 24.
        fps = min(source_fps, 12 if quick else 24)
        source_w, source_h = round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if source_w < 2 or source_h < 2:
            raise ValueError('Invalid source dimensions.')
        longest = 360 if quick else 640
        scale = min(1, longest / max(source_w, source_h))
        width = max(2, int(round(source_w * scale / 2)) * 2)
        height = max(2, int(round(source_h * scale / 2)) * 2)
        frames, times = [], []
        n = 0
        while n / source_fps < max_seconds:
            ok, frame = cap.read()
            if not ok:
                break
            t = n / source_fps
            n += 1
            if t + 1e-8 >= len(frames) / fps:
                frames.append(cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA))
                times.append(t)
        if len(frames) < 3:
            raise ValueError('Video is too short for independent timing.')
        return frames, np.asarray(times), fps
    finally:
        cap.release()


def _register_to_anchor(sample, anchor, sample_mask, anchor_mask):
    """Find RANSAC homography from unmasked background features; no guessed alignment."""
    if sample.shape != anchor.shape:
        return None
    h, w = anchor.shape[:2]
    exclude_a = cv2.dilate(np.uint8(sample_mask > 40), np.ones((7, 7), np.uint8))
    exclude_b = cv2.dilate(np.uint8(anchor_mask > 40), np.ones((7, 7), np.uint8))
    available_a = 255 * np.uint8(exclude_a == 0)
    available_b = 255 * np.uint8(exclude_b == 0)
    sa = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
    an = cv2.cvtColor(anchor, cv2.COLOR_BGR2GRAY)
    # A truly fixed camera is the common case. Check only unoccluded pixels.
    stable = (available_a > 0) & (available_b > 0)
    if stable.sum() > 0.12 * h * w and np.mean(cv2.absdiff(sa, an)[stable] < 12) > .85:
        return np.eye(3)
    detector = cv2.ORB_create(nfeatures=700, fastThreshold=8)
    kp_a, des_a = detector.detectAndCompute(sa, available_a)
    kp_b, des_b = detector.detectAndCompute(an, available_b)
    if des_a is None or des_b is None or len(des_a) < 12 or len(des_b) < 12:
        return None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(des_a, des_b, k=2)
    good = [a for a, b in matches if a.distance < .76 * b.distance]
    if len(good) < 12:
        return None
    src = np.float32([kp_a[m.queryIdx].pt for m in good])
    dst = np.float32([kp_b[m.trainIdx].pt for m in good])
    H, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 2.8)
    if H is None or inliers is None or inliers.sum() < 11 or inliers.sum() < .50 * len(good):
        return None
    corners = np.float32([[[0, 0]], [[w - 1, 0]], [[w - 1, h - 1]], [[0, h - 1]]])
    projected = cv2.perspectiveTransform(corners, H)[:, 0]
    if (not np.isfinite(projected).all() or
            np.max(np.abs(projected)) > 4 * max(h, w) or
            cv2.contourArea(projected.astype(np.float32)) < .35 * w * h or
            cv2.contourArea(projected.astype(np.float32)) > 2.8 * w * h):
        return None
    # Verify that the aligned scenery really resembles the anchor. Reject
    # parallax/lighting mismatches rather than treating RANSAC as infallible.
    registered=cv2.warpPerspective(sa,H,(w,h))
    support=cv2.warpPerspective(available_a,H,(w,h),flags=cv2.INTER_NEAREST)
    common=(support>0)&(available_b>0)
    if common.sum()<.12*h*w or np.mean(cv2.absdiff(registered,an)[common]<32)<.55:
        return None
    return H


def clean_plate(frames, masks, anchor, *, radius=28, max_neighbors=18, donor_exclusions=None):
    """Fill selected-person pixels from nearby aligned, genuinely observed scenery.

    Other people stay intact in the world anchor image; only selected-person
    pixels are replaced. The return's coverage is measured inside this hole.
    """
    img = frames[anchor]
    h, w = img.shape[:2]
    person = cv2.dilate(np.uint8(masks[anchor] > 40), np.ones((7, 7), np.uint8))
    hole = person > 0
    if not hole.any():
        return Plate(img.copy(), 1.0, np.zeros((h, w), np.uint8))
    nearby = [j for j in range(max(0, anchor - radius), min(len(frames), anchor + radius + 1))
              if j != anchor]
    # Spread observations over time, otherwise a slow actor occludes every sample.
    nearby.sort(key=lambda j: (abs(j - anchor), j))
    if len(nearby) > max_neighbors:
        distance_bins = np.linspace(0, len(nearby) - 1, max_neighbors).round().astype(int)
        nearby = [nearby[k] for k in distance_bins]
    samples = []
    for j in nearby:
        donor_mask = masks[j] if donor_exclusions is None else cv2.bitwise_or(masks[j], donor_exclusions[j])
        anchor_mask = masks[anchor] if donor_exclusions is None else cv2.bitwise_or(masks[anchor], donor_exclusions[anchor])
        H = _register_to_anchor(frames[j], img, donor_mask, anchor_mask)
        if H is None:
            continue
        valid_source = np.uint8(donor_mask <= 40) * 255
        valid_source = cv2.erode(valid_source, np.ones((5, 5), np.uint8))
        warped = cv2.warpPerspective(frames[j], H, (w, h))
        valid = cv2.warpPerspective(valid_source, H, (w, h), flags=cv2.INTER_NEAREST)
        valid &= cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, (w, h), flags=cv2.INTER_NEAREST)
        if np.any((valid > 0) & hole):
            samples.append((warped, valid > 0))
    cover = np.zeros((h, w), np.uint16)
    accumulated = np.zeros((h, w, 3), np.float32)
    # Median rejects passing people and stray mismatches; unlike averaging it
    # won't turn a dark-moving limb into a faint stationary ghost.
    if samples:
        colors = np.stack([s[0] for s in samples], axis=0).astype(np.float32)
        valid = np.stack([s[1] for s in samples], axis=0)
        cover = valid.sum(axis=0).astype(np.uint16)
        ordered = np.sort(np.where(valid[:, :, :, None], colors, np.inf), axis=0)
        mid = np.maximum(0, (cover.astype(np.int32) - 1) // 2)
        rows, cols = np.ogrid[:h, :w]
        accumulated = ordered[mid, rows, cols]
    filled = hole & (cover >= 2)
    plate = img.copy()
    plate[filled] = np.uint8(np.clip(accumulated[filled], 0, 255))
    missing = np.uint8(hole & ~filled) * 255
    coverage = float(filled.sum() / max(1, hole.sum()))
    # Inpaint only small holes; larger unknown scenery must never be fabricated.
    if missing.any() and missing.sum() / 255 < 0.012 * h * w:
        plate = cv2.inpaint(plate, missing, 3, cv2.INPAINT_TELEA)
    return Plate(plate, coverage, missing)


def suggest_action_end(masks, fps, start, *, quiet_seconds=.55, release_seconds=.45):
    """Return an earlier highlight end ONLY if motion truly settles before EOF.

    Reuses the already tracked SAM masks. No additional SAM inference.
    Motion incorporates centroid travel and changes in the body silhouette,
    so kicks in place count as action. The LAST significant burst wins, so a
    brief pause in the middle of a dodge does not terminate the highlight.
    If movement continues to the source edge, return None rather than invent
    an ending or chopping the actor's action short.
    """
    if len(masks) < 4 or fps <= 0:
        return None
    scores = np.zeros(len(masks), np.float32)
    good = np.zeros(len(masks), bool)
    previous = None
    for idx, mask in enumerate(masks):
        body = np.uint8(mask > 50)
        if cv2.countNonZero(body) < 60:
            previous = None
            continue
        good[idx] = True
        ys, xs = np.where(body)
        center = np.array([np.median(xs), np.median(ys)])
        scale = max(16., float(np.hypot(np.ptp(xs), np.ptp(ys))))
        if previous is not None:
            prev_body, prev_center, prev_scale = previous
            union = np.count_nonzero((body > 0) | (prev_body > 0))
            iou = np.count_nonzero((body > 0) & (prev_body > 0)) / max(1, union)
            travel = np.linalg.norm(center - prev_center) / max(scale, prev_scale)
            scores[idx] = max(travel, .5 * (1 - iou))
        previous = (body, center, scale)
    scores = cv2.medianBlur(scores.reshape(1, -1), 3).reshape(-1)
    earliest = max(1, math.ceil((start + .30) * fps))
    active = np.flatnonzero((scores > .045) & good &
                            (np.arange(len(masks)) >= earliest))
    if len(active) < max(3, math.ceil(.25 * fps)):
        return None
    last_active = int(active[-1])
    tail_required = max(3, math.ceil(quiet_seconds * fps))
    if len(masks) - last_active - 1 < tail_required:
        return None
    # Do not treat SAM losing the actor as the end of the action.
    if good[last_active+1:].mean() < .85:
        return None
    suggested = (last_active + 1) / fps + release_seconds
    if suggested >= (len(masks)-1) / fps or suggested <= start + .7:
        return None
    return float(suggested)


def world_time(actor_time, start, end, speed):
    if actor_time <= start:
        return actor_time
    return start + max(0.0, min(actor_time, end) - start) * speed


def recovery_frame_count(lag, fps):
    """Allocate enough output frames for visible acceleration and braking.

    With Hermite easing, peak velocity is at most 1.5 * lag / duration
    for the usual 0.1x world speed. Target roughly 2.4x, not a near-cut.
    """
    if lag <= 1e-6:
        return 0
    return max(math.ceil(.85 * fps), math.ceil(lag / 1.6 * fps), 10)


def superspeed_indices(first, last, fps, superspeed=3.):
    """Sample intact source frames, easing from fast playback to 1x.

    The flash hides the cut to the start of the full selected action.
    No actor/world layers are mixed after it. The endpoint is emitted by
    the normal tail.
    """
    span = last - first
    if span < 3:
        return []
    # Reserve a visible, unflashed segment when the source span allows it.
    # For short spans, visibility takes priority over the requested average;
    # never invent source frames or slow the average below 1x.
    n = min(span - 1, max(2, math.ceil(.25 * fps), math.ceil(span / superspeed)))
    # Quadratic ease-out with terminal derivative of 1 source frame/output frame.
    return [first + round(span * (k/n) + (span-n)*(k/n)*(1-k/n))
            for k in range(n)]


def quiet_outro_trim(frames, first, fps):
    """Trim at most half a second of genuinely quiet original footage.

    Preserve at least .45 seconds of quiet settling and never cut active
    motion, the flash, or any accelerated source frames. Whole-frame motion
    also catches an untracked opponent or camera move.
    """
    if fps <= 0 or len(frames) - first < math.ceil(.75 * fps) + 1:
        return 0
    def small(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(cv2.resize(gray, (160, 90),
                                interpolation=cv2.INTER_AREA), (3, 3), 0)
    quiet = 0
    prev = small(frames[-1])
    # Only examine the last 1.1s: the maximum cut is .5s.
    for j in range(len(frames)-2, max(first-1, len(frames)-1-math.ceil(1.1*fps)-1), -1):
        current = small(frames[j])
        diff = cv2.absdiff(current, prev)
        if diff.mean() > .40 or np.mean(diff > 10) > .003:
            break
        quiet += 1
        prev = current
    if quiet < math.ceil(.75 * fps):
        return 0
    return min(math.floor(.5*fps), max(0, quiet-math.ceil(.45*fps)))


def catch_up_world_time(actor_time, start, end, source_end, speed, recovery_end):
    """Advance the delayed world to the activation endpoint, then play the tail.

    Cubic Hermite interpolation uses a slow entrance and normal-speed exit.
    The recovery is an inserted interval, not a jump to the moving actor clock.
    """
    if actor_time <= end:
        return world_time(actor_time, start, end, speed)
    if recovery_end <= end or actor_time >= recovery_end:
        return source_end + max(0., actor_time - recovery_end)
    world_end = world_time(end, start, end, speed)
    lag = max(0., source_end - world_end)
    duration = recovery_end - end
    u = float(np.clip((actor_time - end) / duration, 0, 1))
    # Limit tangents to preserve monotonic motion even for very small lag.
    m0 = min(max(0., speed) * duration, lag)
    m1 = min(duration, lag)
    advance = (3*u*u - 2*u**3)*lag + (u**3 - 2*u*u + u)*m0 + (u**3 - u*u)*m1
    return world_end + advance


def recovery_actor_time(t, end, source_end, sync_source, recovery_end, actor_speed=1.):
    """Advance over real post-action footage, never replay earlier poses."""
    if t <= end:
        return source_end
    if t >= recovery_end:
        return sync_source + t - recovery_end
    span = sync_source - source_end
    duration = recovery_end - end
    u = (t-end)/duration
    m0 = min(actor_speed*duration, span)
    m1 = min(duration, span)
    return source_end + (3*u*u-2*u**3)*span + (u**3-2*u*u+u)*m0 + (u**3-u*u)*m1


def collapse_exposure(image, energy, offset):
    """Single exposure pulse, using the actual contracting ghost pixels.

    No drawn star, lines, or radial spotlight. BGR cyan-white energy.
    """
    image = image.astype(np.float32)
    if offset == 1:
        return .38*image
    if offset == -1:
        # Peak exposure on the first intact source frame hides the splice.
        return .03*image + .97*np.array([255.,255.,245.],np.float32)
    if offset == -2:
        return .78*image + .22*np.array([255.,255.,235.],np.float32)
    if offset != 0:
        return image
    glow = cv2.GaussianBlur(np.clip(np.max(energy, axis=2)/200.,0.,1.).astype(np.float32),
                            (0,0), max(1., image.shape[0]*.012))
    weight = np.clip(.78 + .14*glow,0.,.92)[:,:,None]
    return image*(1-weight) + np.array([255.,255.,235.],np.float32)*weight


def validate_speeds(actor_speed, world_speed, superspeed=3.):
    if not .25 <= actor_speed <= 4:
        raise ValueError('Actor speed must be between 0.25 and 4.')
    if not 0 <= world_speed <= 1:
        raise ValueError('World speed must be between 0 and 1.')
    if not 1.5 <= superspeed <= 6:
        raise ValueError('Superspeed must be between 1.5 and 6.')


def world_mix(actor_time, start, end, exit_style='blend', *, recovery_end=None):
    """Control scenery blending. A highlight never reconnects incompatible clocks.

    'blend' is retained for backward compatibility with earlier callers;
    independent-world rendering uses 'hold', 'hard_cut', or 'catch_up'.
    """
    if exit_style not in {'blend', 'hold', 'hard_cut', 'flash_cut', 'catch_up'}:
        raise ValueError('Unknown world exit style.')
    if exit_style == 'catch_up':
        if recovery_end is None or recovery_end <= end:
            raise ValueError('Catch-up mode requires a recovery time after the activation end.')
        if actor_time <= start or actor_time >= recovery_end:
            return 0.0
        if actor_time >= end:
            progress = float(np.clip((actor_time - end) / (recovery_end - end), 0, 1))
            return 1.0 - progress * progress * (3 - 2 * progress)
        enter = min(.25, (end - start) / 4)
        progress = float(np.clip((actor_time - start) / max(enter, 1e-6), 0, 1))
        return progress * progress * (3 - 2 * progress)
    if exit_style != 'blend':
        if actor_time <= start or (exit_style in {'hard_cut', 'flash_cut'} and actor_time >= end):
            return 0.0
        enter = min(.25, (end-start) / 4)
        progress = float(np.clip((actor_time-start) / max(enter, 1e-6), 0, 1))
        return progress * progress * (3 - 2 * progress)
    if actor_time <= start:
        return 0.0
    if actor_time >= end:
        return 0.0
    enter = min(.25, (end - start) / 4)
    leave = min(.45, (end - start) / 4)
    progress = min((actor_time - start) / enter, (end - actor_time) / leave, 1.)
    progress = float(np.clip(progress, 0, 1))
    return progress * progress * (3 - 2 * progress)


def world_flow_fields(earlier, later):
    """Compute bidirectional optical flow once per adjacent world-frame pair."""
    gray_a = cv2.cvtColor(earlier, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(later, cv2.COLOR_BGR2GRAY)
    params = (.5, 3, 19, 3, 5, 1.1, 0)
    return (cv2.calcOpticalFlowFarneback(gray_a, gray_b, None, *params),
            cv2.calcOpticalFlowFarneback(gray_b, gray_a, None, *params))


def interpolate_world_pair(earlier, later, fraction, *, method='flow', flow_fields=None, hard_occlusions=False):
    """CPU motion-compensated intermediate WORLD frame (no selected-actor compositing).

    Low-consistency / occluded regions use a temporal crossfade instead of
    introducing a hard frame switch. The two inputs must already be clean,
    registered plates from adjacent source times.
    """
    if method not in {'flow', 'nearest'}:
        raise ValueError('Unknown world interpolation mode.')
    f = float(fraction)
    if not 0 <= f <= 1 or earlier.shape != later.shape or earlier.dtype != np.uint8:
        raise ValueError('Invalid world frames or interpolation fraction.')
    if f <= 1e-6:
        return earlier.copy()
    if f >= 1 - 1e-6:
        return later.copy()
    nearest = earlier if f < .5 else later
    if method == 'nearest':
        return nearest.copy()
    h, w = earlier.shape[:2]
    flow_a, flow_b = flow_fields if flow_fields is not None else world_flow_fields(earlier, later)
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32),
                         np.arange(h, dtype=np.float32))
    x0 = xx - f * flow_a[:, :, 0]
    y0 = yy - f * flow_a[:, :, 1]
    x1 = xx - (1 - f) * flow_b[:, :, 0]
    y1 = yy - (1 - f) * flow_b[:, :, 1]
    earlier_float = earlier.astype(np.float32)
    later_float = later.astype(np.float32)
    warped_a = cv2.remap(earlier, x0, y0, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    warped_b = cv2.remap(later, x1, y1, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    at_a = cv2.remap(flow_a, x0, y0, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)
    at_b = cv2.remap(flow_b, x1, y1, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)
    disagreement = np.linalg.norm(at_a + at_b, axis=2)
    motion = np.maximum(np.linalg.norm(at_a, axis=2), np.linalg.norm(at_b, axis=2))
    photometric = np.mean(np.abs(warped_a.astype(np.float32) -
                                 warped_b.astype(np.float32)), axis=2)
    inside = ((x0 >= 0) & (x0 <= w - 1) & (y0 >= 0) & (y0 <= h - 1) &
              (x1 >= 0) & (x1 <= w - 1) & (y1 >= 0) & (y1 <= h - 1))
    # A hard accept/reject decision can create visible seams. A lightly
    # feathered confidence mask keeps the safe path conservative.
    confidence = np.clip((2.6 + .13 * motion - disagreement) / 2.0, 0, 1)
    confidence *= np.clip((45. - photometric) / 22., 0, 1)
    confidence *= inside
    confidence = cv2.GaussianBlur(confidence.astype(np.float32), (3, 3), .6)
    interpolation = (1 - f) * warped_a.astype(np.float32) + f * warped_b.astype(np.float32)
    temporal_blend = (nearest.astype(np.float32) if hard_occlusions else
                      (1 - f) * earlier_float + f * later_float)
    output = confidence[:, :, None] * interpolation + \
             (1 - confidence[:, :, None]) * temporal_blend
    return np.uint8(np.clip(output + .5, 0, 255))


def distinct_from_recent(mask, history, max_iou=.72):
    """Reject nearly identical world-space silhouettes without shifting poses."""
    candidate = mask > 50
    if not candidate.any():
        return False
    for prior in history:
        previous = prior.mask > 50
        union = np.count_nonzero(candidate | previous)
        if union and np.count_nonzero(candidate & previous) / union >= max_iou:
            return False
    return True


def protect_actor_from_opponent(actor, other):
    """Exclude pixels occupied by the separately tracked opponent.

    A selected SAM mask alone does not encode which person is in front when
    two people overlap. Small dilation conservatively protects hand edges.
    """
    blocked = cv2.dilate(np.uint8(other > 50) * 255, np.ones((3, 3), np.uint8))
    return cv2.bitwise_and(np.uint8(actor > 50) * 255, cv2.bitwise_not(blocked))


def ghost_pixels_not_over_protection(exposed, claimed, protection):
    """Paint only ghost pixels not owned by newer ghosts or live protected regions."""
    protected = cv2.bitwise_or(claimed, protection)
    return cv2.bitwise_and(exposed, cv2.bitwise_not(protected))


def _mask_box(mask):
    ys, xs = np.where(mask > 50)
    if xs.size == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return {
        'x0': x0, 'x1': x1, 'y0': y0, 'y1': y1,
        'w': max(1, x1 - x0 + 1), 'h': max(1, y1 - y0 + 1),
        'cx': float(np.median(xs)), 'cy': float(np.median(ys)),
    }


def _align_actor_mask(source_mask, target_mask):
    """Simple CPU affine alignment from one actor silhouette to another."""
    src = _mask_box(source_mask)
    dst = _mask_box(target_mask)
    if src is None or dst is None:
        return None
    scale = float(np.clip(0.5 * (dst['w'] / src['w'] + dst['h'] / src['h']), 0.7, 1.4))
    tx = dst['cx'] - scale * src['cx']
    ty = dst['cy'] - scale * src['cy']
    return np.float32([[scale, 0, tx], [0, scale, ty]])


def recover_live_subject(frames, frame, alpha, frame_index, masks, occluder_masks=None, *,
                         radius=12, max_neighbors=10, confirmed_missing=None):
    """Repair small real-time punch occlusions from other, observed actor poses.

    A source-time hand can hide a piece of the fast actor, even when that hand
    is elsewhere at the slowed-world time. Only fill within the SOURCE-time
    other-person mask, supported by >=2 aligned actor observations. Do not
    expand the live actor with entire neighboring silhouettes: that created
    implausible limbs and ate into the puncher in earlier iterations.
    """
    original = np.uint8(alpha > 50) * 255
    recovered = np.zeros_like(original)
    if occluder_masks is None or not cv2.countNonZero(original):
        return original, frame.astype(np.float32), recovered
    other_source = np.uint8(occluder_masks[frame_index] > 50) * 255
    if not cv2.countNonZero(other_source):
        return original, frame.astype(np.float32), recovered
    box = _mask_box(original)
    h, w = original.shape
    gate = np.zeros((h, w), np.uint8)
    padx = max(4, int(0.10 * box['w']))
    pady = max(4, int(0.06 * box['h']))
    gate[max(0, box['y0']-pady):min(h, box['y1']+pady+1),
         max(0, box['x0']-padx):min(w, box['x1']+padx+1)] = 255
    # Only source-time intrusions close to the person's visible boundary.
    neighborhood = cv2.dilate(original, np.ones((19, 19), np.uint8))
    possible = cv2.bitwise_and(other_source, gate)
    possible = cv2.bitwise_and(possible, neighborhood)
    # In the renderer, recovery and ghost exclusion must rely on the SAME
    # temporal missing-body evidence. A nearby puncher is not permission to
    # expand David's live layer into otherwise valid ghost pixels.
    if confirmed_missing is not None:
        possible = cv2.bitwise_and(possible, np.uint8(confirmed_missing > 50) * 255)
    if not cv2.countNonZero(possible):
        return original, frame.astype(np.float32), recovered
    candidates = [j for j in range(max(0, frame_index-radius), min(len(frames), frame_index+radius+1))
                  if j != frame_index and np.any(masks[j] > 50)]
    candidates.sort(key=lambda j: (abs(j-frame_index), j))
    support = np.zeros((h, w), np.uint16)
    color_sum = np.zeros((h, w, 3), np.float32)
    seen = 0
    for j in candidates:
        if seen >= max_neighbors:
            break
        warp = _align_actor_mask(masks[j], original)
        if warp is None:
            continue
        warped = cv2.warpAffine(masks[j], warp, (w,h), flags=cv2.INTER_NEAREST)
        # The pixels MUST belong to the actor in this neighbor, not the puncher.
        valid = (warped > 50) & (possible > 0)
        if not np.any(valid):
            continue
        colors = cv2.warpAffine(frames[j], warp, (w,h), flags=cv2.INTER_LINEAR)
        color_sum[valid] += colors[valid].astype(np.float32)
        support[valid] += 1
        seen += 1
    recovered = np.uint8((support >= 2) & (possible > 0) & (original == 0))*255
    if not cv2.countNonZero(recovered):
        return original, frame.astype(np.float32), recovered
    restored = frame.astype(np.float32).copy()
    valid = recovered > 0
    restored[valid] = color_sum[valid] / support[valid,None]
    matte = cv2.bitwise_or(original, recovered)
    return matte, restored, recovered


def world_opponent_mask(first, second, fraction, *, flow_fields=None):
    """Align the opponent matte to the SAME optical-flow-timed world plate.

    A raw union of source frame i and i+1 masks can put the protection arm in
    two places while the interpolated puncher exists between those places.
    Warping both masks and retaining the closer original covers the flow
    compositor's nearest-frame fallback at occlusion boundaries.
    """
    f = float(fraction)
    if not 0 <= f <= 1 or first.shape != second.shape:
        raise ValueError('Mask pair or interpolation fraction is invalid.')
    if f < 1e-6:
        return np.uint8(first > 50)*255
    if f >= 1-1e-6:
        return np.uint8(second > 50)*255
    if flow_fields is None:
        # Nearest-world mode is handled by the caller; never invent a mask warp.
        return np.uint8(first > 50)*255 if f < 0.5 else np.uint8(second > 50)*255
    a, b = flow_fields
    h, w = first.shape
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    m0 = cv2.remap(first, xx-f*a[:,:,0], yy-f*a[:,:,1], cv2.INTER_NEAREST,
                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    m1 = cv2.remap(second, xx-(1-f)*b[:,:,0], yy-(1-f)*b[:,:,1], cv2.INTER_NEAREST,
                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    # Both sources can contribute to a blended intermediate world frame.
    nearest = first if f < .5 else second
    combined = cv2.bitwise_or(m0, m1)
    combined = cv2.bitwise_or(combined, nearest)
    return np.uint8(combined > 50)*255


def composite_world_opponent(canvas, world_plate, opponent, strength, grade_style):
    """Restore exact slowed-world puncher pixels *above ghosts*, not above David.

    Apply before restoring the fast actor, so the fast actor remains foreground
    by default. No fast-time opponent pixels can enter through this function.
    """
    if not np.any(opponent) or strength <= 0:
        return canvas
    world_graded = lime_mint_grade(world_plate, np.zeros(opponent.shape, np.uint8),
                                  strength, grade_style)
    matte = cv2.GaussianBlur(np.uint8(opponent > 50).astype(np.float32), (3,3), .65)
    matte *= float(np.clip(strength, 0, 1))
    return canvas*(1-matte[:,:,None]) + world_graded*matte[:,:,None]


def source_time_missing_body(actor_masks, opponent_masks, index, *, radius=8):
    """Estimate only *observed* source-time occlusion, never mere proximity.

    SAM masks describe visible pixels, so a true occlusion usually creates a
    hole rather than overlapping instance masks. A missing body patch is
    credible only when both nearby source-time actor observations predict the
    same pixels beneath the current opponent mask. This is a mask-only gate:
    it never expands the live actor or fabricates color/limbs.

    For ambiguous or long occlusions, return an empty mask rather than hiding
    otherwise valid ghosts across the puncher's entire arm.
    """
    actor = np.uint8(actor_masks[index] > 50) * 255
    other = np.uint8(opponent_masks[index] > 50) * 255
    if not np.any(actor) or not np.any(other):
        return np.zeros_like(actor)
    box = _mask_box(actor)
    # Source-time missing pixels can only be counted inside the actor's
    # visible extent; nearby puncher pixels outside it are not evidence.
    interior = np.zeros_like(actor)
    interior[box['y0']:box['y1'] + 1, box['x0']:box['x1'] + 1] = 255
    candidates = (other > 0) & (actor == 0) & (interior > 0)
    if not np.any(candidates):
        return np.zeros_like(actor)

    # Require agreement from one earlier and one later observation. This
    # limits single-frame silhouette noise and ambiguous near-contact.
    reliable = []
    for direction in (-1, 1):
        for distance in range(1, radius + 1):
            j = index + direction * distance
            if not (0 <= j < len(actor_masks)):
                break
            donor = np.uint8(actor_masks[j] > 50) * 255
            if not np.any(donor):
                continue
            # Try unchanged camera coordinates first. For translating actors,
            # the existing modest silhouette alignment is a fallback.
            aligned = donor
            overlap = cv2.countNonZero(cv2.bitwise_and(aligned, actor))
            current_area = max(1, cv2.countNonZero(actor))
            if overlap < .80 * current_area:
                transform = _align_actor_mask(donor, actor)
                if transform is not None:
                    warped = cv2.warpAffine(donor, transform,
                                            (actor.shape[1], actor.shape[0]),
                                            flags=cv2.INTER_NEAREST)
                    warped_overlap = cv2.countNonZero(cv2.bitwise_and(warped, actor))
                    if warped_overlap > overlap:
                        aligned, overlap = warped, warped_overlap
            # Evidence has to agree with most already-visible David pixels.
            if overlap < .80 * current_area:
                continue
            donor_area = cv2.countNonZero(aligned)
            if not .70 <= donor_area / current_area <= 1.65:
                continue
            # Reject donors that themselves have the puncher's arm crossing the
            # proposed missing region: an occluded donor proves nothing there.
            support = candidates & (aligned > 50) & (opponent_masks[j] <= 50)
            if np.any(support):
                reliable.append((direction, support))
                break

    if len(reliable) < 2:
        return np.zeros_like(actor)
    # Only pixels supported by BOTH temporal observations are considered
    # missing-body pixels. Nearby but non-occluding arms contribute nothing.
    confirmed = reliable[0][1] & reliable[1][1]
    return np.uint8(confirmed) * 255


def source_time_contact_protection(actor, other, *, missing=None):
    """Suppress ghosts only at temporally verified, still-hidden body pixels.

    Never mask the entire nearby source-time puncher's arm: that arm belongs to
    the FAST clock and may not appear at the same position in the slow world.
    """
    if missing is None or not np.any(missing > 50):
        return np.zeros_like(actor, np.uint8)
    return np.uint8((missing > 50) & (other > 50) & (actor <= 50)) * 255


def flow_propagate_mask(prev_frame, curr_frame, mask):
    """Advance a mask one frame using the backward optical flow.

    Only used for short opponent tracking gaps; never infer a long lost track.
    """
    if mask is None or not np.any(mask > 50):
        return np.zeros(prev_frame.shape[:2], np.uint8)
    previous = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    current = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
    # Backward flow maps pixels of the current frame to the previous frame.
    backward = cv2.calcOpticalFlowFarneback(current, previous, None, .5, 3, 19, 3, 5, 1.1, 0)
    h, w = mask.shape
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    result = cv2.remap(np.uint8(mask > 50) * 255,
                       xx + backward[:, :, 0], yy + backward[:, :, 1],
                       cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return result


def repair_short_opponent_gaps(frames, masks, *, max_gap=3):
    """Fill only brief *missing* opponent masks using adjacent observed frames.

    A two-person SAM track occasionally has a blank frame. Losing red matte
    protection for that instant lets an old blue ghost paint over the puncher.
    A few frames of optical-flow extrapolation is conservative; leave long
    gaps blank and report them instead of manufacturing an identity.
    """
    if len(frames) != len(masks):
        raise ValueError('Opponent masks must match decoded source frames.')
    fixed = [np.uint8(m > 50) * 255 for m in masks]
    observed = [i for i, m in enumerate(fixed) if np.any(m)]
    if not observed:
        return fixed, 0
    repaired = 0
    observed_set = set(observed)
    for i in range(1, len(fixed)):
        if np.any(fixed[i]):
            continue
        left = next((j for j in range(i-1, -1, -1) if j in observed_set), None)
        right = next((j for j in observed if j > i), None)
        # Avoid seeding anything before the first actual SAM detection.
        if left is None or i - left > max_gap:
            continue
        if right is not None and right - left - 1 > max_gap:
            continue
        if right is None and i - left > max_gap:
            continue
        previous = fixed[i-1]
        if not np.any(previous):
            continue
        predicted = flow_propagate_mask(frames[i-1], frames[i], previous)
        if np.any(predicted):
            fixed[i] = predicted
            repaired += 1
    return fixed, repaired


def stabilize_world_opponent_mask(frames, masks, index, *, neighbor_distance=1):
    """Conservatively fill partial SAM matte holes at the slowed-world time.

    A present-but-incomplete SAM mask is not repaired by short-gap propagation.
    Warp the nearby observed opponent masks into this *same* world frame and
    union only candidates with substantial support on the current opponent.
    This is protection, not foreground generation: the actual color still
    comes from the world plate at this timestamp.
    """
    base = np.uint8(masks[index] > 50) * 255
    area = cv2.countNonZero(base)
    if area < 40:
        # Never manufacture an unverified person from an entirely blank mask.
        return base
    h, w = base.shape
    source_gray = cv2.cvtColor(frames[index], cv2.COLOR_BGR2GRAY)
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    stable = base.copy()
    for j in (index - neighbor_distance, index + neighbor_distance):
        if not 0 <= j < len(frames) or cv2.countNonZero(masks[j]) < 40:
            continue
        other_gray = cv2.cvtColor(frames[j], cv2.COLOR_BGR2GRAY)
        backward = cv2.calcOpticalFlowFarneback(source_gray, other_gray, None,
                                                .5, 3, 19, 3, 5, 1.1, 0)
        aligned = cv2.remap(masks[j], xx + backward[:, :, 0], yy + backward[:, :, 1],
                            cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        aligned = np.uint8(aligned > 50) * 255
        overlap = cv2.countNonZero(cv2.bitwise_and(base, aligned))
        # Reject disconnected blobs, identity swaps and implausible expansions.
        if overlap < .72 * area:
            continue
        extra = cv2.bitwise_and(aligned, cv2.bitwise_not(stable))
        if cv2.countNonZero(extra) > .35 * area:
            continue
        stable = cv2.bitwise_or(stable, aligned)
    return stable


def source_occlusion_capture_unsafe(alpha, other, recovered, *, missing=None):
    """Reject an incomplete *new* ghost only for confirmed missing body area.

    Mere proximity to the puncher must never veto a snapshot. Already-captured
    ghosts remain in the trail independently of this decision.
    """
    if missing is None:
        return False
    missing_unrecovered = (missing > 50) & (other > 50) & (recovered <= 50)
    actor_area = cv2.countNonZero(np.uint8(alpha > 50))
    return np.count_nonzero(missing_unrecovered) > max(12, int(.02 * actor_area))


def ghost_pixels_not_over_opponent(exposed, claimed, opponent):
    """Backward-compatible alias for tests and older callers."""
    return ghost_pixels_not_over_protection(exposed, claimed, opponent)


def render_selected_from_arrays(frames, masks, output, fps, *, count=8, start=None, end=None,
                                world_speed=.1, actor_speed=1., ending_mode='anime', ghost_style='anime_bold',
                                grade_style='cinematic', camera_mode='original', stages_path=None,
                                coverage_threshold=.75, clip_mode='full',
                                world_interpolation='flow', occluder_masks=None, diagnostic_path=None,
                                trim_quiet_outro=False, superspeed=3., superspeed_strategy="full"):
    """Frame-by-frame pure renderer; testable with deterministic synthetic masks.

    Speeds are source seconds per output second during activation.
    """
    if len(frames) != len(masks) or len(frames) < 3:
        raise ValueError('Source and tracked masks must match.')
    validate_speeds(actor_speed, world_speed, superspeed)
    if superspeed_strategy not in {"full", "primary"}:
        raise ValueError("Unknown superspeed strategy.")
    if clip_mode not in {'highlight', 'full'}:
        raise ValueError('Clip mode must be highlight or full.')
    if world_interpolation not in {'flow', 'nearest'}:
        raise ValueError('Unknown world interpolation mode.')
    h, w = frames[0].shape[:2]
    duration = len(frames) / fps
    start = float(start if start is not None else duration * .10)
    automatic_end = None
    if end is None and clip_mode == 'highlight':
        automatic_end = suggest_action_end(masks, fps, start)
    # Full-video mode needs a deactivation cut; a highlight can end on an
    # observed settled pose. If none exists, keep the original endpoint.
    end = float(end if end is not None else
                automatic_end if automatic_end is not None else
                (len(frames)-1) / fps if clip_mode == 'highlight' else duration * .88)
    output_count = (min(len(frames), int(math.floor(end * fps + 1e-5)) + 1)
                    if automatic_end is not None else len(frames))
    if not 0 <= start < end <= duration:
        raise ValueError('Activation range must be within the input clip.')
    # Align the shared rendezvous to an actual source frame. Do not target
    # the nonexistent frame at len(frames)/fps.
    source_end = min((len(frames)-1)/fps, round(end*fps)/fps)
    if source_end <= start:
        raise ValueError('Activation must span at least one source frame.')
    end = source_end
    if actor_speed != 1:
        end = start + (source_end - start) / actor_speed
        output_count = math.ceil(output_count + (end - source_end) * fps - 1e-8)

    recovery_end = None
    recovery_duration = 0.
    sync_source = source_end

    def actor_position(output_frame):
        t = output_frame / fps
        if t <= start:
            source_t = t
        elif t < end:
            source_t = start + (t - start) * actor_speed
        elif recovery_end is not None:
            source_t = recovery_actor_time(t, end, source_end, sync_source, recovery_end, actor_speed)
        else:
            source_t = source_end + t - end
        return float(np.clip(source_t*fps, 0, len(frames)-1))

    def actor_index(output_frame):
        return math.floor(actor_position(output_frame)+1e-8)
    masks = [np.uint8(m > 50) * 255 for m in masks]
    if occluder_masks is not None:
        if len(occluder_masks) != len(frames):
            raise ValueError('Opponent masks must match source frames.')
        if any(m.shape != masks[0].shape for m in occluder_masks):
            raise ValueError('Opponent mask dimensions must match video.')
        occluder_masks, opponent_repaired = repair_short_opponent_gaps(frames, occluder_masks)
        # The red-clicked person must never be stored as a blue ghost.
        masks = [protect_actor_from_opponent(actor, other)
                 for actor, other in zip(masks, occluder_masks)]
    else:
        opponent_repaired = 0
    # Optional, no-new-model temporal cutout stabilization. Works on the REAL
    # tracked mask sequence, chooses one validated donor per overlap episode.
    # Disable with TIMEWEAVE_STABILIZED_CUTOUT=0 to A/B against the baseline.
    stabilized_enabled = (os.getenv('TIMEWEAVE_STABILIZED_CUTOUT', '1').lower()
                          not in {'0', 'off', 'false', 'no'})
    stabilized = (StabilizedCutout(frames, masks, occluder_masks, fps)
                  if stabilized_enabled and occluder_masks is not None else None)
    stabilized_used_frames = 0
    stabilized_repaired_pixels = 0
    # Sample the world reconstruction *before* rendering. A background that was
    # never observed is not good evidence for an independently slowed world.
    # In a static or nearly static opening, the chosen actor may not reveal
    # the background until several seconds later. A 36-frame donor window is
    # insufficient at 24 FPS, silently disabling the requested slowdown.
    # First try local observations; only when coverage is low, search the FULL
    # clip for geometrically registered, real background observations.
    # _register_to_anchor rejects incompatible camera views.
    expanded_plate_indices = set()
    rescued_plate_indices = set()
    @lru_cache(maxsize=24)
    def plate_at(j):
        local = clean_plate(frames, masks, j, radius=min(36, len(frames)-1))
        if local.coverage >= coverage_threshold or len(frames) <= 37:
            return local
        expanded_plate_indices.add(j)
        distant = clean_plate(frames, masks, j, radius=len(frames)-1,
                              max_neighbors=min(40, len(frames)-1))
        if distant.coverage > local.coverage + 1e-6:
            if distant.coverage >= coverage_threshold:
                rescued_plate_indices.add(j)
            return distant
        return local
    check_frames = np.linspace(round(start*fps), max(round(start*fps), round(end*fps)-1), 5).astype(int)
    tests = [plate_at(min(len(frames)-1, max(0,round(world_time(j/fps, start, end, world_speed)*fps))))
             for j in check_frames if actor_speed != world_speed]
    insufficient = [p.coverage for p in tests if p.coverage < coverage_threshold]
    effective_speed = actor_speed if insufficient else world_speed
    warning = ('Too little scenery was visible behind the primary subject. '
               'The scenery follows the actor speed for this clip.' if insufficient else None)
    exit_style = 'hold' if clip_mode == 'highlight' else 'hard_cut'
    # Snap-back switches to a single original-footage clock after the flash.
    # Keep the legacy dual-clock recovery only for the other ending mode.
    fast_indices = []
    outro_trimmed = 0
    flash_first_output = math.ceil(end*fps - 1e-8)
    fast_first_output = flash_first_output
    fast_sync_index = round(source_end*fps)
    post_flash_frames = 0
    superspeed_warning = None
    superspeed_mode = 'none'
    if ending_mode == 'converge':
        # The first half of the pulse is on the collapsing composite; its
        # second half is on a held, intact source frame. Neither half spends
        # any accelerated samples. At 24 fps this is the same four-frame pulse.
        post_flash_frames = 2 if fps >= 18 else 1
        fast_first_output += post_flash_frames
        # Replay the full selected action independently of world delay.
        replay_start = max(0, min(fast_sync_index, round(start*fps)))
        fast_indices = superspeed_indices(replay_start, fast_sync_index, fps, superspeed)
        if not fast_indices:
            superspeed_warning = 'Selected action is too short for accelerated replay (at least three source-frame intervals required).'
        else:
            superspeed_mode = 'full_action_replay'
            notices = []
            if len(fast_indices) < math.ceil(.25*fps):
                notices.append('Selected action is too short for a 0.25 s visible superspeed segment.')
            applied = (fast_sync_index-fast_indices[0])/len(fast_indices)
            if applied <= actor_speed:
                notices.append('Available source motion limits replay to a speed no greater than the primary subject speed.')
            elif applied < superspeed-.35:
                notices.append('Replay speed was reduced to keep accelerated frames visible after the flash.')
            superspeed_warning = ' '.join(notices) or None
        exit_style = 'flash_cut'
        # Retain a short raw outro in a highlight, all remaining frames in Full.
        tail_count = len(frames)-fast_sync_index
        if clip_mode == 'highlight':
            tail_count = min(tail_count, max(1, round(.30*fps)))
        elif trim_quiet_outro:
            outro_trimmed = quiet_outro_trim(frames, fast_sync_index, fps)
            tail_count -= outro_trimmed
        output_count = fast_first_output + len(fast_indices) + tail_count
    elif clip_mode == 'full':
        world_at_end = world_time(end, start, end, effective_speed)
        lag = source_end - world_at_end
        if lag > 1e-6:
            # Spend a small part of the real outro during recovery, leaving a
            # normal-speed tail if available. No reverse/repeated actor motion.
            tail_frames = max(0, len(frames)-1-round(source_end*fps))
            advance_frames = min(round(.40*fps), max(0, tail_frames-round(.18*fps)))
            if tail_frames and advance_frames == 0:
                advance_frames = 1
            sync_source = source_end + advance_frames/fps
            recovery_frames = recovery_frame_count(sync_source-world_at_end, fps)
            recovery_duration = recovery_frames / fps
            recovery_end = end + recovery_duration
            output_count += recovery_frames - advance_frames
            # Highlights also retain a short observed normal-speed tail.
            if clip_mode == 'highlight':
                tail = min(.30, max(0., (len(frames)-1)/fps-sync_source))
                output_count = max(output_count, math.floor((recovery_end+tail)*fps+1e-7)+1)
            output_count = max(output_count, math.ceil(recovery_end*fps)+1)
            exit_style = 'catch_up'
    # Report only mask losses relevant to the actual effect, not the untracked
    # lead-in before the user's initial SAM click (or the unused outro).
    opponent_missing = 0
    if occluder_masks is not None:
        needed = set()
        for i in range(output_count):
            t = i/fps
            if not start <= t < (recovery_end if recovery_end is not None else end):
                continue
            needed.add(actor_index(i))  # source-time contact protection
            j = (catch_up_world_time(t,start,end,sync_source,effective_speed,recovery_end)
                 if recovery_end is not None else world_time(t,start,end,effective_speed))*fps
            needed.add(min(len(frames)-1, max(0, int(math.floor(j)))))
            needed.add(min(len(frames)-1, max(0, int(math.ceil(j)))))
        opponent_missing = sum(not np.any(occluder_masks[j]) for j in needed)
    camera = FollowCamera(w, h, 1.12) if camera_mode == 'follow' else None
    ghost_limit = min(max(2, int(count)), MAX_AFTERIMAGES)
    # All captures remain until the ending, including the FIRST silhouette.
    # The slider is a CAP, not a target: capture only distinct movement.
    # Keep a minimum time separation so fast video does not flood the trail.
    collapse_duration = (min(.30, .24 * (end - start))
                         if ending_mode == 'converge' else min(.5, (end - start)/5))
    build_duration = max(.2, end - start - collapse_duration)
    capture_interval = max(.035, build_duration / max(1, ghost_limit))
    trail = EchoTrail(ghost_limit, persistent=True, min_interval=capture_interval)
    saved = {}
    # Freeze the target at the last observed actor position inside the
    # activation window, not the moving center during collapse. Use reliable
    # masks even if the actor is missing in the exact end frame.
    anchor_idx = min(len(masks) - 1, max(0, round(source_end * fps)))
    while anchor_idx > 0 and not np.any(masks[anchor_idx] > 50):
        anchor_idx -= 1
    collapse_target = None
    if np.any(masks[anchor_idx] > 50):
        moment = cv2.moments(masks[anchor_idx])
        collapse_target = (moment['m10']/moment['m00'], moment['m01']/moment['m00'])
    @lru_cache(maxsize=12)
    def flow_for_pair(j):
        return world_flow_fields(plate_at(j).image, plate_at(j+1).image)

    @lru_cache(maxsize=48)
    def source_occlusion_at(j):
        if occluder_masks is None:
            return np.zeros_like(masks[j])
        return source_time_missing_body(masks, occluder_masks, j)

    @lru_cache(maxsize=24)
    def live_recovery_at(j):
        if occluder_masks is None:
            alpha = masks[j]
            return alpha, frames[j].astype(np.float32), np.zeros_like(alpha)
        # Once a reference patch is accepted for an overlap episode, reuse it
        # through that short window. Don't fall back to independently selected
        # donors per frame, as that caused the jacket to flicker.
        if stabilized is not None and any(abs(r.frame_index-j) <= stabilized.window
                                           for r in stabilized.refs):
            return stabilized.repair(j)
        return recover_live_subject(frames, frames[j], masks[j], j, masks,
                                    occluder_masks, confirmed_missing=source_occlusion_at(j))

    @lru_cache(maxsize=48)
    def opponent_mask_at_source_index(j):
        # This is a world-clock protection matte; nearby SAM frames can safely
        # fill small missing portions only when the opponent is consistently
        # observed in the same spatial region.
        return stabilize_world_opponent_mask(frames, occluder_masks, j)

    def opponent_at_world(j, fraction):
        if occluder_masks is None:
            return np.zeros((h,w), np.uint8)
        if fraction < 1e-6 or j+1 >= len(frames) or world_interpolation == 'nearest':
            return opponent_mask_at_source_index(j)
        if (plate_at(j).coverage < coverage_threshold or
                plate_at(j+1).coverage < coverage_threshold):
            return opponent_mask_at_source_index(j) if fraction < .5 else opponent_mask_at_source_index(j+1)
        return world_opponent_mask(opponent_mask_at_source_index(j), opponent_mask_at_source_index(j+1), fraction,
                                   flow_fields=flow_for_pair(j))

    @lru_cache(maxsize=12)
    def recovery_plate_at(j):
        # Never fill an actor hole with a puncher's arm from another timestamp.
        if occluder_masks is None:
            return plate_at(j)
        return clean_plate(frames, masks, j, radius=min(36,len(frames)-1),
                           donor_exclusions=occluder_masks)

    @lru_cache(maxsize=12)
    def recovery_flow(j):
        return world_flow_fields(recovery_plate_at(j).image, recovery_plate_at(j+1).image)

    @lru_cache(maxsize=12)
    def raw_flow(j):
        return world_flow_fields(frames[j], frames[j+1])

    def recovery_live(position):
        # Interpolate only adjacent real actor poses, premultiplied by their
        # masks so the fast-time puncher cannot leak into the slow world.
        j = min(len(frames)-1, int(math.floor(position+1e-8)))
        f = position-j
        a, image, recovered = live_recovery_at(j)
        if f <= 1e-6 or j+1 >= len(frames):
            return a, image, recovered
        b, next_image, next_recovered = live_recovery_at(j+1)
        if not a.any() or not b.any():
            return (a,image,recovered) if f<.5 else (b,next_image,next_recovered)
        fa,fb = raw_flow(j)
        xx,yy = np.meshgrid(np.arange(w,dtype=np.float32), np.arange(h,dtype=np.float32))
        def warp(mat, flow, amount):
            return cv2.remap(mat.astype(np.float32),xx-amount*flow[:,:,0],yy-amount*flow[:,:,1],
                             cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        aa,bb = a.astype(np.float32)/255., b.astype(np.float32)/255.
        wa,wb = warp(aa,fa,f),warp(bb,fb,1-f)
        ma=(1-f)*wa; mb=f*wb
        combined=ma+mb
        pixels=((1-f)*warp(image*aa[:,:,None],fa,f)+f*warp(next_image*bb[:,:,None],fb,1-f)) / np.maximum(combined[:,:,None],1e-6)
        # The closer warped pose owns ambiguous silhouette pixels.
        support = ((wa if f<.5 else wb)>.5)
        return np.uint8(support)*255, pixels, (recovered if f<.5 else next_recovered)

    def sampled_world(j, fraction, recovering=False):
        get_plate = recovery_plate_at if recovering else plate_at
        first = get_plate(j)
        if fraction < 1e-6 or world_interpolation == 'nearest':
            return first
        second = get_plate(min(len(frames)-1, j + 1))
        if first.coverage < coverage_threshold or second.coverage < coverage_threshold:
            # Avoid blending a clean world with a frame containing an actor clone.
            return first if fraction < .5 else second
        return Plate(interpolate_world_pair(first.image, second.image, fraction,
                                            flow_fields=(recovery_flow(j) if recovering else flow_for_pair(j)),
                                            hard_occlusions=recovering),
                     min(first.coverage, second.coverage), first.missing | second.missing)
    # Primary-only replay: advance the world at 1x to the shared endpoint.
    # Preflight the complete interval, so fallback never cuts mid-action.
    primary_replay = False
    primary_fallback = None
    replay_transforms = {}
    fast_world_indices = list(fast_indices)
    if superspeed_strategy == 'primary' and fast_indices:
        candidate_world = list(range(fast_sync_index-len(fast_indices), fast_sync_index))
        for a, b in zip(fast_indices, candidate_world):
            if not masks[a].any() or not masks[b].any():
                primary_fallback = 'Primary mask missing during replay.'
                break
            if occluder_masks is not None and (not occluder_masks[a].any() or not occluder_masks[b].any()):
                primary_fallback = 'Secondary mask missing during replay.'
                break
            if a == b:
                replay_transforms[(a,b)] = np.eye(3)
                continue
            plate = recovery_plate_at(b)
            if plate.coverage < max(.75, coverage_threshold) or np.count_nonzero(plate.missing) >= .012*h*w:
                primary_fallback = 'Insufficient observed background for primary-only replay.'
                break
            am = masks[a] if occluder_masks is None else cv2.bitwise_or(masks[a], occluder_masks[a])
            bm = masks[b] if occluder_masks is None else cv2.bitwise_or(masks[b], occluder_masks[b])
            transform = _register_to_anchor(frames[a], frames[b], am, bm)
            if transform is None:
                primary_fallback = 'Camera alignment failed during primary-only replay.'
                break
            replay_transforms[(a,b)] = transform
        if primary_fallback is None:
            primary_replay = True
            fast_world_indices = candidate_world
            superspeed_mode = 'primary_action_replay'
            note = ('Experimental: the world plays at 1x from a later source time; '
                    'shadows and interactions may not match the retimed primary subject.')
        else:
            replay_transforms.clear()
            note = 'Primary-only replay fell back to full-video replay: ' + primary_fallback
        superspeed_warning = ' '.join(x for x in (superspeed_warning, note) if x)

    def primary_replay_layers(a, b):
        if a == b:
            other = (occluder_masks[b] if occluder_masks is not None else np.zeros_like(masks[b]))
            return frames[b].astype(np.float32), masks[a], frames[a].astype(np.float32), other
        transform = replay_transforms[(a,b)]
        scene = recovery_plate_at(b).image.astype(np.float32).copy()
        other = (opponent_mask_at_source_index(b) if occluder_masks is not None else np.zeros_like(masks[b]))
        keep = (other > 50) & (masks[b] == 0)
        scene[keep] = frames[b][keep]
        alpha, foreground, _ = live_recovery_at(a)
        opacity = alpha.astype(np.float32)/255.
        support = cv2.warpPerspective(opacity, transform, (w,h))
        premul = cv2.warpPerspective(foreground.astype(np.float32)*opacity[:,:,None], transform, (w,h))
        foreground = premul / np.maximum(support[:,:,None], 1e-6)
        alpha = np.uint8(support > .5)*255
        alpha[other > 50] = 0
        return scene, alpha, foreground, other

    last_capture = None
    last_capture_time = float('-inf')
    writer = imageio_ffmpeg.write_frames(str(output), (w,h), fps=fps, pix_fmt_in='bgr24',
                                        codec='libx264', macro_block_size=1,
                                        output_params=['-vf','pad=ceil(iw/2)*2:ceil(ih/2)*2','-preset','veryfast'])
    stages = StageRecorder(stages_path, w, h, fps) if stages_path is not None else None
    # An A/B output from the SAME masks and timeline; it omits only blue ghosts.
    # Keep this writer independent of the real output, so default rendering is unchanged.
    diagnostic_writer = (imageio_ffmpeg.write_frames(
        str(diagnostic_path), (w,h), fps=fps, pix_fmt_in='bgr24',
        codec='libx264', macro_block_size=1,
        output_params=['-vf','pad=ceil(iw/2)*2:ceil(ih/2)*2','-preset','veryfast'])
        if diagnostic_path is not None else None)
    written = 0
    skipped_similar = 0
    recovery_positions = []
    actor_recovery_positions = []
    recovery_low_coverage = 0
    speed_streak = SpeedStreak(max_age=.25)
    streak_pose = np.eye(3)
    streak_previous = None
    streak_visible_frames = 0
    try:
        writer.send(None)
        if stages is not None:
            stages.writer.send(None)
        if diagnostic_writer is not None:
            diagnostic_writer.send(None)
        for output_frame in range(output_count):
            t = output_frame / fps
            if ending_mode == 'converge' and output_frame >= flash_first_output:
                # Stable mode uses one intact source frame. The opt-in
                # experimental mode separately samples the primary and world.
                k = output_frame - fast_first_output
                flashing = k < 0
                fast = 0 <= k < len(fast_indices)
                j = ((fast_indices[0] if fast_indices else fast_sync_index) if flashing else
                     fast_indices[k] if fast else fast_sync_index + k - len(fast_indices))
                world_j = (fast_world_indices[0] if flashing and fast_indices else
                           fast_world_indices[k] if fast else j)
                frame = frames[j]
                alpha = masks[j]
                opponent = (occluder_masks[j] if occluder_masks is not None
                            else np.zeros_like(alpha))
                ribbon_view = np.zeros_like(frame)
                canvas = frame.astype(np.float32)
                replaying_primary = primary_replay and (fast or flashing)
                scene_view = frame
                if replaying_primary:
                    scene, alpha, foreground, opponent = primary_replay_layers(j, world_j)
                    scene_view = np.uint8(np.clip(scene,0,255))
                    if j != world_j:
                        matte = cv2.GaussianBlur(alpha.astype(np.float32)/255., (3,3), .65)
                        matte[(opponent > 50) | (alpha == 0)] = 0.
                        canvas = scene*(1-matte[:,:,None]) + foreground*matte[:,:,None]
                no_ribbon = np.uint8(np.clip(canvas,0,255))
                if fast:
                    # Feed all intermediate source poses into the original ribbon.
                    # Only intact sampled frames are emitted to the video.
                    if streak_previous is None:
                        speed_streak.advance(frame, masks[j], streak_pose, t)
                    else:
                        for q in range(streak_previous+1, j+1):
                            prev_mask = cv2.bitwise_or(masks[q-1], occluder_masks[q-1]) if occluder_masks is not None else masks[q-1]
                            step = camera_step(frames[q-1], frames[q], prev_mask)
                            if step is None:
                                speed_streak.clear()
                                streak_pose = np.eye(3)
                            else:
                                streak_pose = step @ streak_pose
                            sample_time = t - (j-q)/((j-streak_previous)*fps)
                            speed_streak.advance(frames[q], masks[q], streak_pose, sample_time)
                    ribbon, opacity, _ = speed_streak.render(frame.shape, streak_pose, t)
                    # A restrained cyan tint on the existing directional ribbon.
                    # Fade only the graphic, never blend bodies across times.
                    ribbon = .82*ribbon + .18*np.array([255., 216., 90.], np.float32)
                    if replaying_primary and j != world_j:
                        transform = replay_transforms[(j,world_j)]
                        premul = cv2.warpPerspective(ribbon*opacity[:,:,None],transform,(w,h))
                        opacity = cv2.warpPerspective(opacity,transform,(w,h))
                        ribbon = premul / np.maximum(opacity[:,:,None],1e-6)
                    opacity *= min(1., (len(fast_indices)-k)/max(1., .20*fps))
                    protected = cv2.dilate(cv2.bitwise_or(alpha,opponent),np.ones((5,5),np.uint8))
                    opacity[protected>0] = 0.
                    canvas += opacity[:,:,None]*(ribbon-canvas)
                    ribbon_view = np.uint8(np.clip(ribbon*opacity[:,:,None],0,255))
                    streak_visible_frames += int(np.any(opacity > .02))
                    streak_previous = j
                raw_view = no_ribbon
                if camera is not None:
                    view = camera.matrix(alpha)
                    canvas = cv2.warpAffine(canvas,view,(w,h),borderMode=cv2.BORDER_REPLICATE)
                    raw_view = cv2.warpAffine(no_ribbon,view,(w,h),borderMode=cv2.BORDER_REPLICATE)
                # Finish the pulse on held source pixels, before the first
                # unflashed accelerated sample. No body layers are mixed.
                if flashing:
                    canvas = collapse_exposure(canvas, None, -1-(k+post_flash_frames))
                final = np.uint8(np.clip(canvas,0,255))
                writer.send(final)
                if diagnostic_writer is not None:
                    diagnostic_writer.send(raw_view)
                if stages is not None:
                    stages.write(frame,scene_view,np.zeros_like(alpha),alpha,ribbon_view,final,
                        {'mask':'Primary-only composite' if replaying_primary else 'Original source frame', 'saved':False,'actor_frame':j,
                         'actor_position':float(j),'world_frame':world_j,'world_position':float(world_j),
                         'world_recovering':False,'superspeed_recovery':fast,'flash_frame':flashing,'echoes':[],
                         'world_coverage':1.,'live_recovered_pixels':0,
                         'opponent_world_pixels':int(cv2.countNonZero(opponent)),
                         'source_contact_pixels':0,'confirmed_missing_body_pixels':0,
                         'occluded_pose_skipped':False,'opponent_mask_missing_at_world':False},
                        alpha,alpha,opponent=opponent,overlay_source=final)
                written += 1
                continue
            position = actor_position(output_frame)
            i = actor_index(output_frame)
            recovering = exit_style == 'catch_up' and end <= t < recovery_end
            frame = frames[i]
            alpha = masks[i]
            live_protection, live_source, recovered_live = (recovery_live(position) if recovering else live_recovery_at(i))
            is_stabilized_frame = (stabilized is not None and
                    any(abs(r.frame_index-i)<=stabilized.window for r in stabilized.refs))
            if is_stabilized_frame and np.any(recovered_live):
                stabilized_used_frames += 1
                stabilized_repaired_pixels += int(cv2.countNonZero(recovered_live))
            strength = world_mix(t, start, end, exit_style, recovery_end=recovery_end)
            # The tint snaps off at the first frame after collapse. World time
            # continues to catch up independently underneath the neutral grade.
            if ending_mode == 'converge' and t >= end:
                strength = 0.
            synced = effective_speed == actor_speed or (strength <= 0 and not recovering) or (not alpha.any() and not recovering)
            world_seconds = (catch_up_world_time(t,start,end,sync_source,effective_speed,recovery_end)
                             if exit_style == 'catch_up' else
                             world_time(t,start,end,effective_speed))
            world_position = i if synced else min(len(frames)-1., world_seconds*fps)
            if recovering:
                recovery_positions.append(float(world_position))
                actor_recovery_positions.append(position)
            world_idx = int(math.floor(world_position))
            world_fraction = world_position - world_idx
            if world_interpolation == 'nearest':
                world_idx = min(len(frames)-1, round(world_position))
                world_fraction = 0.0
            plate = None if synced else sampled_world(world_idx, world_fraction, recovering)
            bg_coverage = plate.coverage if plate is not None else 1.
            if recovering and bg_coverage < coverage_threshold:
                recovery_low_coverage += 1
            if bg_coverage < coverage_threshold and not recovering:
                # This frame uses the synced fallback, including its opponent mask.
                plate = None
                world_idx, world_fraction = i, 0.
            # Protect the unselected person at the WORLD timestamp, not the
            # actor's faster source timestamp. Otherwise painting a ghost over
            # the puncher's fist makes the fist look cyan even with good SAM.
            if recovering and occluder_masks is not None:
                k = min(len(frames)-1,world_idx+1)
                world_protection = world_opponent_mask(occluder_masks[world_idx],occluder_masks[k],world_fraction,
                    flow_fields=raw_flow(world_idx) if k>world_idx and world_fraction>1e-6 else None)
            else:
                world_protection = opponent_at_world(world_idx, world_fraction)
            world_protection = cv2.dilate(world_protection, np.ones((3, 3), np.uint8))
            # A punch at source time may uncover missing actor pixels after
            # retiming. Do not treat mere proximity as occlusion. Suppress
            # ghosts only where temporal observations verify the missing body
            # and the current live layer has not recovered those pixels.
            missing_source = source_occlusion_at(i)
            source_contact = (source_time_contact_protection(
                live_protection, occluder_masks[i], missing=missing_source)
                if occluder_masks is not None else np.zeros_like(alpha))
            ghost_block = cv2.bitwise_or(world_protection, live_protection)
            ghost_block = cv2.bitwise_or(ghost_block, source_contact)
            scene = frame.copy() if plate is None else plate.image.copy()
            if recovering and occluder_masks is not None:
                k = min(len(frames)-1, world_idx+1)
                raw_world = (interpolate_world_pair(frames[world_idx],frames[k],world_fraction,
                            flow_fields=raw_flow(world_idx),hard_occlusions=True)
                            if k>world_idx and world_fraction>1e-6 else frames[world_idx])
                # Preserve the real world-time opponent, without reintroducing
                # the old selected actor at mixed/occluded silhouette borders.
                old_actor = cv2.bitwise_or(masks[world_idx],masks[k]) if world_fraction>1e-6 else masks[world_idx]
                valid_opponent = (world_protection>0) & (old_actor==0)
                scene[valid_opponent] = raw_world[valid_opponent]
            graded = (scene.astype(np.float32) if not live_protection.any() else
                      lime_mint_grade(scene, live_protection, strength, grade_style))
            canvas = graded.copy()
            # Previously the ghost snapshot used the punched-out raw SAM
            # mask, so its missing torso exposed an older blue ghost behind.
            # Save verified reconstructed pixels if possible; otherwise skip
            # a strongly occluded candidate instead of storing a blue arm hole.
            candidate_mask = live_protection
            capture_unsafe = (occluder_masks is not None and
                              source_occlusion_capture_unsafe(
                                  alpha, occluder_masks[i], recovered_live,
                                  missing=missing_source))
            if (start <= t < end - collapse_duration and np.any(alpha) and
                    not capture_unsafe and len(trail.history) < ghost_limit):
                if distinct_from_recent(candidate_mask, list(trail.history)[-2:], max_iou=.68):
                    serial = trail.serial
                    trail.advance(np.uint8(np.clip(live_source,0,255)), candidate_mask, np.eye(3), t)
                    if trail.serial != serial:
                        saved[serial] = min(1., (t-start) / max(.1, build_duration))
                        last_capture_time = t
                        last_capture = output_frame
                        # Keep the first capture. The cap rejects NEW captures;
                        # it never evicts the earliest ghost to make room.
                else:
                    skipped_similar += 1
            phase = float(np.clip((t-(end-collapse_duration))/collapse_duration, 0, 1))
            visible = (trail.visible(live_protection, np.eye(3), t, phase, ending_mode=ending_mode,
                                     collapse_target=collapse_target if ending_mode == 'converge' else None,
                                     rapid=ending_mode == 'converge')
                       if alpha.any() else [])
            # Once captured, a ghost must remain until the selected ending.
            # No idle-time fade when the actor pauses or no new pose qualifies.
            ghost_only = np.zeros_like(canvas)
            # Newest-first, disjoint ownership: adjacent ghosts can form a
            # sequence, but the same pixel won't be painted repeatedly into
            # an opaque cyan wall. No snapshot is artificially repositioned.
            claimed = np.zeros(alpha.shape, np.uint8)
            for echo, warp, exposed, opacity in visible:
                alpha_strength = opacity
                if alpha_strength <= 0:
                    continue
                uncovered = ghost_pixels_not_over_protection(exposed, claimed, ghost_block)
                if not np.any(uncovered):
                    continue
                paint_textured_pose(canvas, echo.frame, warp, uncovered, saved[echo.serial],
                                   alpha_strength, ghost_style)
                paint_textured_pose(ghost_only, echo.frame, warp, uncovered, saved[echo.serial],
                                   alpha_strength, ghost_style)
                claimed = cv2.bitwise_or(claimed, np.uint8(uncovered > 30) * 255)
            if visible and ghost_style == 'soft':
                canvas = .42 * graded + .58 * canvas
            # The puncher lives at the slowed WORLD clock. Restore his real
            # pixels after painting blue afterimages and before the fast actor.
            if plate is not None and plate.coverage >= coverage_threshold and occluder_masks is not None:
                canvas = composite_world_opponent(canvas, plate.image, world_protection,
                                                  strength, grade_style)
            original_alpha = cv2.GaussianBlur(live_protection.astype(np.float32) / 255., (5,5), .9)
            canvas = canvas * (1 - original_alpha[:,:,None]) + live_source.astype(np.float32) * original_alpha[:,:,None]
            if diagnostic_writer is not None:
                # Diagnostic has exactly the same source/world timestamps, grade,
                # opponent restoration, live mask, and camera transform as final.
                # The ONLY deliberate difference is omission of cyan afterimages.
                layers_canvas = graded.copy()
                if plate is not None and plate.coverage >= coverage_threshold and occluder_masks is not None:
                    layers_canvas = composite_world_opponent(layers_canvas, plate.image, world_protection,
                                                             strength, grade_style)
                layers_canvas = (layers_canvas * (1 - original_alpha[:,:,None]) +
                                 live_source.astype(np.float32) * original_alpha[:,:,None])
            # Once both clocks meet, stop reconstructing the scene. This
            # avoids a repaired actor matte popping over the original outro.
            if t >= end and synced:
                canvas = frame.astype(np.float32)
                if diagnostic_writer is not None:
                    layers_canvas = canvas.copy()
            if camera is not None:
                from .effects import follow_frame
                view = camera.matrix(alpha)
                canvas = cv2.warpAffine(canvas, view, (w,h), borderMode=cv2.BORDER_REPLICATE)
                if diagnostic_writer is not None:
                    layers_canvas = cv2.warpAffine(layers_canvas, view, (w,h), borderMode=cv2.BORDER_REPLICATE)
            # A single dark-to-bright impact (no repeated strobe), inspired
            # by the reference's cutaway. Independent of the recovery clock.
            pre_flash = False
            if ending_mode == 'converge':
                flash_frame = max(0, math.ceil(end*fps - 1e-8) - 1)
                offset = flash_frame - output_frame
                # Four frames at 24 fps; two in low-fps preview, so the
                # pulse stays brief. Its peak is on the first raw frame.
                flash_offsets = (0,1) if fps >= 18 else (0,)
                if offset in flash_offsets and t > end-collapse_duration:
                    pre_flash = True
                    energy = (cv2.warpAffine(ghost_only, view, (w,h)) if camera is not None else ghost_only)
                    pulse_offset = offset if fps >= 18 else 1
                    canvas = collapse_exposure(canvas, energy, pulse_offset)
                    if diagnostic_writer is not None:
                        layers_canvas = collapse_exposure(layers_canvas, energy, pulse_offset)
            if diagnostic_writer is not None:
                diagnostic_writer.send(np.uint8(np.clip(layers_canvas,0,255)))
            final = np.uint8(np.clip(canvas,0,255))
            writer.send(final)
            if stages is not None:
                stages.write(frame,scene,np.zeros_like(alpha),live_protection,np.uint8(ghost_only),final,
                             {'mask':'Selected SAM subject','saved':last_capture==output_frame,
                              'actor_frame':i, 'actor_position':round(position,4), 'world_frame':round(world_idx + world_fraction),
                              'world_position':round(float(world_position),4), 'world_recovering':recovering,
                              'flash_frame':pre_flash, 'superspeed_recovery':False,
                              'echoes':[e.serial for e,*_ in visible], 'world_coverage':round(bg_coverage,3),
                              'live_recovered_pixels': int(cv2.countNonZero(recovered_live)),
                              'live_recovery_method': ('stabilized_temporal' if is_stabilized_frame and
                                                        np.any(recovered_live) else 'none' if is_stabilized_frame
                                                        else 'legacy_or_none'),
                              'opponent_world_pixels': int(cv2.countNonZero(world_protection)),
                              'occluded_pose_skipped': bool(capture_unsafe),
                              'source_contact_pixels': int(cv2.countNonZero(source_contact)),
                              'confirmed_missing_body_pixels': int(cv2.countNonZero(missing_source)),
                              'opponent_mask_missing_at_world': bool(occluder_masks is not None and
                                                                     not np.any(occluder_masks[world_idx]))},
                             live_protection,alpha, opponent=world_protection,
                             overlay_source=final, source_contact=source_contact)
            written += 1
    finally:
        writer.close()
        if stages is not None:
            stages.writer.close()
        if diagnostic_writer is not None:
            diagnostic_writer.close()
    return {'diagnostic_video': Path(diagnostic_path).name if diagnostic_path is not None else None,
            'video': Path(output).name,'fps': fps,'frames':written,'duration':written/fps,
            'activation_window':[start,end], 'peak_visible_afterimages':min(trail.serial,ghost_limit),
            'source_activation_window':[start,source_end], 'actor_speed':actor_speed,
            'detected_frames':sum(bool(m.any()) for m in masks),
            'world_speed_requested':world_speed,'world_speed_applied':effective_speed,
            'background_extended_donor_frames': len(expanded_plate_indices),
            'background_rescued_frames': len(rescued_plate_indices),
            'world_warning':warning, 'selected_subject':True,
            'extraction_model':'sam_fast','sam_matte_frames':sum(bool(m.any()) for m in masks),
            'camera_mode':camera_mode,'ghost_style':ghost_style,'grade_style':grade_style,
            'ending_mode':ending_mode, 'clip_mode':clip_mode,
            'world_exit_style':exit_style, 'ghost_limit':ghost_limit,
            'quiet_outro_trimmed_frames':outro_trimmed,
            'quiet_outro_trimmed_seconds':outro_trimmed/fps,
            'superspeed_requested':superspeed,
            'superspeed_mode':superspeed_mode,
            'superspeed_strategy_requested':superspeed_strategy,
            'superspeed_primary_fallback':primary_fallback,
            'superspeed_world_source_indices':fast_world_indices,
            'superspeed_world_average_applied':((fast_sync_index-fast_world_indices[0])/len(fast_world_indices) if fast_world_indices else None),
            'superspeed_warning':superspeed_warning,
            'superspeed_ribbon_frames':streak_visible_frames,
            'flash_splice_start':flash_first_output/fps if ending_mode == 'converge' else None,
            'flash_post_frames':post_flash_frames,
            'superspeed_average_applied':((fast_sync_index-fast_indices[0])/len(fast_indices) if fast_indices else None),
            'superspeed_recovery_frames':len(fast_indices),
            'superspeed_recovery_duration':len(fast_indices)/fps,
            'superspeed_source_frames':([fast_indices[0],fast_sync_index] if fast_indices else None),
            'superspeed_source_indices':fast_indices,
            'superspeed_recovery_start':fast_first_output/fps if fast_indices else None,
            'superspeed_sync_source_time':fast_sync_index/fps if ending_mode == 'converge' else None,
            'world_recovery_end':recovery_end,
            'world_recovery_duration':recovery_duration,
            'world_sync_source_time':sync_source,
            'actor_recovery_source_frames':[round(source_end*fps),round(sync_source*fps)],
            'actor_recovery_rendered_positions':len(set(round(x,4) for x in actor_recovery_positions)),
            'world_recovery_rendered_frames':len(recovery_positions),
            'world_recovery_peak_speed': max(np.diff(recovery_positions), default=0.).item() if len(recovery_positions)>1 else 0.,
            'world_recovery_low_coverage_frames':recovery_low_coverage,
            'world_recovery_source_frames': ([round(world_time(end,start,end,effective_speed)*fps),
                                               min(len(frames)-1,round(sync_source*fps))]
                                              if recovery_end is not None else None),
            'stabilized_cutout_enabled':stabilized is not None,
            'stabilized_cutout_anchor_frames':[r.frame_index for r in stabilized.refs] if stabilized else [],
            'stabilized_cutout_repaired_frames':stabilized_used_frames,
            'stabilized_cutout_repaired_pixels':stabilized_repaired_pixels,
            'world_interpolation':world_interpolation,
            'similar_pose_candidates_skipped':skipped_similar,
            'held_ghosts_through_buildup':True,
            'collapse_order':'farthest_first' if ending_mode=='converge' else 'stationary_dissolve',
            'collapse_anchor_frame':anchor_idx,
            'opponent_protection_frames':sum(m.any() for m in occluder_masks) if occluder_masks is not None else 0,
            'opponent_flow_repaired_frames': opponent_repaired,
            'opponent_missing_mask_frames': opponent_missing,
            'opponent_tracking_warning': ('Secondary-subject mask missing for some frames; afterimage protection is partial.'
                                          if occluder_masks is not None and opponent_missing else None),
            'action_end_detected':automatic_end is not None,
            'inspection':{'video':Path(stages_path).name,'tile_size':
                          [w+(w%2),h+(h%2)],'frames':stages.details} if stages else None}


def process_selected_activation(source, output, *, points, seed_time=0., count=8, extraction_model='sam_fast',
                                quick_preview=True, world_speed=.1, actor_speed=1., start=None, end=None,
                                ending_mode='anime', camera_mode='original', ghost_style='anime_bold',
                                grade_style='cinematic', clip_mode='full', world_interpolation='flow',
                                trim_quiet_outro=False, superspeed=3., superspeed_strategy="full"):
    validate_speeds(actor_speed, world_speed, superspeed)
    if superspeed_strategy not in {"full", "primary"}:
        raise ValueError("Unknown superspeed strategy.")
    if extraction_model not in SAM_RESOLUTIONS:
        raise ValueError('Selected-subject world timing requires SAM 2.1 Tiny.')
    points = validate_prompt(points, seed_time)
    frames, times, fps = read_clip(source, quick=quick_preview)
    if seed_time > times[-1]:
        raise ValueError('Selected time is outside this video.')
    tracker = SamTracker(SAM_RESOLUTIONS[extraction_model])
    def seed_at(t, frame):
        return prompt_at(points, t, frame) if t >= seed_time - .5/fps else None
    protect_opponent = any(p['label'] == 0 for p in points)
    # Negative clicks still disambiguate selected actor in SAM, but also seed
    # a second object ID in the SAME SAM pass for slower-world occlusion.
    # With no negative click, keep the original single-object tracking path.
    selected = list(tracker.track(zip(times, frames), seed_at, protect_others=True)
                    if protect_opponent else tracker.track(zip(times, frames), seed_at))
    masks = [entry[2] if entry[2] is not None else np.zeros(entry[1].shape[:2], np.uint8)
             for entry in selected]
    opponent_masks = ([entry[3] if entry[3] is not None else np.zeros(entry[1].shape[:2], np.uint8)
                       for entry in selected] if protect_opponent else None)
    if sum(bool(m.any()) for m in masks) < max(2, len(masks)*.25):
        raise ValueError('SAM lost the primary subject. Choose a clearer frame and refine selection.')
    # We only track forward from the selected frame. Start world timing after
    # this point so the slow background can NEVER contain an unmasked copy.
    if start is None:
        start=max(len(frames)/fps * .10, seed_time+.12)
    # Preserve an unspecified highlight end so the renderer can inspect tracked
    # masks and choose the settled action ending. The old prefill here silently
    # disabled auto-ending in the real SAM/API path (unit tests bypassed it).
    if end is None and clip_mode != 'highlight':
        end = len(frames)/fps * .88
    latest_end = float(end if end is not None else (len(frames)-1)/fps)
    if latest_end-start < .65:
        raise ValueError('Select the primary subject earlier in the clip, before the action begins.')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    video_path = output / 'trail.mp4'
    stages_path = output / 'stages.mp4'
    result = render_selected_from_arrays(frames,masks,video_path,fps,count=count,start=start,end=end,
                                          world_speed=world_speed,actor_speed=actor_speed,ending_mode=ending_mode,
                                          camera_mode=camera_mode,ghost_style=ghost_style,
                                          grade_style=grade_style,stages_path=stages_path,
                                          clip_mode=clip_mode, world_interpolation=world_interpolation,
                                          occluder_masks=opponent_masks,
                                          diagnostic_path=output / 'layers_only.mp4',
                                          trim_quiet_outro=trim_quiet_outro,superspeed=superspeed,
                                          superspeed_strategy=superspeed_strategy)
    # Explicit-layer alternative is an OPTIONAL comparison, not a replacement.
    # It uses masks from this same SAM tracking pass. Keep real output unchanged.
    if os.getenv('TIMEWEAVE_EXPLICIT_LAYER_DIAGNOSTIC','0').lower() in {'1','true','yes'}:
        try:
            from .layer_diagnostic import export_explicit_layer_diagnostic
            diagnostic=export_explicit_layer_diagnostic(
                frames,masks,opponent_masks,output,fps=fps,start=start,
                end=result['activation_window'][1],world_speed=result['world_speed_applied'],
                actor_speed=actor_speed, timeline=result['inspection']['frames'],
                comparison_mp4=output/'layers_only.mp4')
            result['explicit_layer_diagnostic']=diagnostic['comparison_image']
            result['explicit_layer_frame_results']=diagnostic['frames']
        except Exception as exc:
            # A failed experimental diagnostic must never break normal renders.
            result['explicit_layer_diagnostic_error']=str(exc)
    # Keep the soundtrack on the actor's clock, including the normal-speed outro.
    audio_filter = []
    if result['ending_mode'] == 'converge':
        begin, finish = result['source_activation_window']
        sync = result['superspeed_sync_source_time']
        span = max(0., result['flash_splice_start']-begin)
        recovery = result['superspeed_recovery_duration'] + result['flash_post_frames']/fps
        tempo = math.sqrt(actor_speed)
        # Do not replay the already-heard action audio during the flash splice.
        # Pad the activation audio with silence for the brief speed segment.
        audio_filter = ['-af',
            f'asplit=3[a][b][c];[a]atrim=end={begin},asetpts=PTS-STARTPTS[x];'
            f'[b]atrim=start={begin}:end={finish},asetpts=PTS-STARTPTS,'
            f'atempo={tempo},atempo={tempo},apad,atrim=duration={span+recovery}[y];'
            f'[c]atrim=start={sync},asetpts=PTS-STARTPTS[z];[x][y][z]concat=n=3:v=0:a=1']
    elif actor_speed != 1 or result['world_recovery_duration'] > 0:
        begin, finish = result['source_activation_window']
        span = (finish - begin) / actor_speed
        recovery = result['world_recovery_duration']
        sync = result['world_sync_source_time']
        # Use the same source endpoint as the visual clock. Recovery audio is
        # padded rather than replayed; the original outro starts at sync.
        tempo = math.sqrt(actor_speed)
        audio_filter = ['-af',
            f'asplit=3[a][b][c];[a]atrim=end={begin},asetpts=PTS-STARTPTS[x];'
            f'[b]atrim=start={begin}:end={sync},asetpts=PTS-STARTPTS,'
            f'atempo={tempo},atempo={tempo},apad,atrim=duration={span+recovery}[y];'
            f'[c]atrim=start={sync},asetpts=PTS-STARTPTS[z];[x][y][z]concat=n=3:v=0:a=1']
    with_audio = output / 'with_audio.mp4'
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-i',str(video_path),'-i',str(source),
                    '-map','0:v:0','-map','1:a:0?',*audio_filter,'-c:v','copy','-c:a','aac','-t',str(result['duration']),
                    '-movflags','+faststart',str(with_audio)],check=True,capture_output=True)
    with_audio.replace(video_path)
    result['extraction_model']=extraction_model
    result['sam_resolution']=SAM_RESOLUTIONS[extraction_model]
    result['mask_missing_frames']=sum(not m.any() for m in masks)
    result['opponent_protection_requested']=protect_opponent
    return result
