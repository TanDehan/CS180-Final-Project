"""Camera registration, local registered backgrounds, and shadow-aware subject masks."""
import cv2
import numpy as np


def scene_discontinuity(previous, current):
    # Compare corresponding scene regions and ignore shared letterbox bars.
    a, b = [cv2.resize(img, (64, 48), interpolation=cv2.INTER_AREA)
            for img in (previous, current)]
    active = np.maximum(a.max(axis=2), b.max(axis=2)) > 20
    delta = cv2.absdiff(a, b).mean(axis=2)
    return active.any() and np.mean(delta[active] > 40) > 0.65


def camera_step(previous, current, subject=None):
    """Map previous image coordinates to current coordinates. None marks a broken track."""
    gray = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
    target = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    background = None
    if subject is not None:
        occupied = cv2.dilate(np.uint8(subject > 40), np.ones((9, 9), np.uint8))
        background = np.uint8((occupied == 0) * 255)
    points = cv2.goodFeaturesToTrack(gray, 260, 0.01, max(4, min(h, w) // 40),
                                     mask=background)
    if points is not None and len(points) >= 12:
        moved, status, _ = cv2.calcOpticalFlowPyrLK(gray, target, points, None)
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(target, gray, moved, None)
        keep = (status.ravel() > 0) & (reverse.ravel() > 0)
        keep &= np.linalg.norm(points[:, 0] - back[:, 0], axis=1) < 1.25
        a, b = points[keep, 0], moved[keep, 0]
        if len(a) >= 10:
            model, inliers = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC,
                                                        ransacReprojThreshold=2)
            if model is not None:
                good = a[inliers.ravel().astype(bool)]
                scale = np.linalg.norm(model[0, :2])
                if (len(good) >= max(10, len(a) * 0.55) and 0.85 < scale < 1.18
                        and np.ptp(good[:, 0]) > w * 0.32 and np.ptp(good[:, 1]) > h * 0.25):
                    transform = np.vstack([model, [0, 0, 1]])
                    aligned = cv2.warpAffine(gray, model, (w, h), borderMode=cv2.BORDER_REPLICATE)
                    if np.mean(cv2.absdiff(aligned, target) < 20) > 0.60:
                        return transform
    if np.mean(cv2.absdiff(gray, target) < 8) > 0.90:
        return np.eye(3)
    return None


class CameraPath:
    def __init__(self, frames):
        self.frames = frames
        self.poses = [np.eye(3)]
        self.shots = [0]
        for previous, current in zip(frames, frames[1:]):
            step = camera_step(previous, current)
            self.poses.append(np.eye(3) if step is None else step @ self.poses[-1])
            self.shots.append(self.shots[-1] + int(step is None))

    def background(self, index):
        """Estimate median color only from observations covering each anchor pixel."""
        h, w = self.frames[index].shape[:2]
        neighbors = [i for i in range(max(0, index-12), min(index+13, len(self.frames)))
                     if self.shots[i] == self.shots[index]]
        # A slow or briefly stationary limb can occupy a local window for most
        # of its frames. Include distant observations with similar camera poses.
        corners = np.array([[0,0,1],[w,0,1],[0,h,1],[w,h,1]], dtype=float).T
        for i in np.linspace(0,len(self.frames)-1,min(19,len(self.frames))).astype(int):
            if self.shots[i] != self.shots[index] or i in neighbors:
                continue
            relative = self.poses[index] @ np.linalg.inv(self.poses[i])
            if np.max(np.abs((relative @ corners - corners)[:2])) < min(h,w)*0.08:
                neighbors.append(i)
        neighbors.sort()
        samples = np.linspace(0, len(neighbors)-1, min(15, len(neighbors))).round().astype(int)
        stack = []
        support = np.zeros((h, w), np.int16)
        full = np.ones((h, w), np.uint8)
        for j in samples:
            i = neighbors[j]
            matrix = (self.poses[index] @ np.linalg.inv(self.poses[i]))[:2]
            color = cv2.warpAffine(self.frames[i], matrix, (w, h))
            valid = cv2.warpAffine(full, matrix, (w, h), flags=cv2.INTER_NEAREST)
            color[valid == 0] = 255
            stack.append(color)
            support += valid
        ordered = np.sort(np.stack(stack), axis=0)
        median_index = np.maximum(0, (support-1)//2)
        rows, cols = np.ogrid[:h, :w]
        return ordered[median_index, rows, cols], (support >= 3).astype(np.uint8)


def subject_mask(frame, background, valid, threshold, previous_center=None, *, select_center=None, select_box=None, strict=False):
    """Identify one motion component, optionally pinned to a chosen person.

    select_center uses image pixel coordinates; strict=True never falls back to
    the largest component when the chosen subject cannot be located.
    """
    fg = frame.astype(np.float32)
    bg = background.astype(np.float32)
    brightness = (fg * bg).sum(axis=2) / np.maximum(1, (bg * bg).sum(axis=2))
    chroma_error = np.abs(fg - bg * brightness[:, :, None]).max(axis=2)
    shadow = ((brightness > 0.40) & (brightness < 0.95) & (chroma_error < 10)
              & (bg.max(axis=2) > 35))
    raw_change = cv2.absdiff(frame, background).max(axis=2)
    change = cv2.GaussianBlur(raw_change, (3, 3), 0)
    # Hysteresis: strong chromatic changes identify moving subjects. Recover
    # adjoining weaker limb pixels, including changes in dark clothing.
    fg_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg_gray = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY).astype(np.float32)
    fg_detail = fg_gray - cv2.GaussianBlur(fg_gray,(7,7),1.6)
    bg_detail = bg_gray - cv2.GaussianBlur(bg_gray,(7,7),1.6)
    likely_shadow = shadow & ((chroma_error<4) | (np.abs(fg_detail-brightness*bg_detail)<5))
    strong = (change >= threshold) & ~shadow & (valid>0)
    weak = (change >= max(7,threshold*0.50)) & (raw_change>=max(6,threshold*.40)) & ~likely_shadow & (valid>0)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
    pixels = cv2.morphologyEx(weak.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(pixels)
    h, w = pixels.shape
    candidates = np.flatnonzero((stats[1:, -1] >= max(35, pixels.size * 0.001))
                                & (stats[1:, -1] <= pixels.size * 0.4)) + 1
    seeds = np.bincount(labels[strong].ravel(), minlength=len(stats))
    candidates = candidates[seeds[candidates] >= np.maximum(6, stats[candidates,-1]*0.04)]
    if select_box is not None and len(candidates):
        x0,y0,x1,y1=np.asarray(select_box,float)
        h0,w0=labels.shape
        x0,y0=max(0,int(x0)),max(0,int(y0))
        x1,y1=min(w0,int(np.ceil(x1))),min(h0,int(np.ceil(y1)))
        if x1 <= x0 or y1 <= y0:
            return np.zeros_like(pixels), None
        roi_labels=labels[y0:y1,x0:x1]
        inside_counts=np.bincount(roi_labels.ravel(),minlength=len(stats))
        keep=(inside_counts[candidates] >= np.maximum(6, 0.20*stats[candidates,-1]))
        candidates=candidates[keep]
        if not len(candidates):
            return np.zeros_like(pixels), None
    if select_center is not None and len(candidates):
        # Explicit selection is an identity constraint, not a soft suggestion.
        # Suppress other moving people rather than switching to the largest.
        point = np.asarray(select_center, dtype=float)
        distance = np.linalg.norm(centers[candidates] - point, axis=1)
        within = distance < 0.16 * np.hypot(w, h)
        if strict:
            candidates = candidates[within]
            distance = distance[within]
        if not len(candidates):
            return np.zeros_like(pixels), None
        # Prefer a component that actually contains the clicked/expected point.
        bbox = stats[candidates, :4]
        inside = ((point[0] >= bbox[:, 0] - 4) &
                  (point[0] <= bbox[:, 0] + bbox[:, 2] + 4) &
                  (point[1] >= bbox[:, 1] - 4) &
                  (point[1] <= bbox[:, 1] + bbox[:, 3] + 4))
        scores = -distance / max(1.0, np.hypot(w, h)) + 0.25 * inside
    else:
        if previous_center is not None and len(candidates):
            distance = np.linalg.norm(centers[candidates] - previous_center, axis=1)
            candidates = candidates[distance < 0.18 * np.hypot(w, h)]
        if not len(candidates):
            return np.zeros_like(pixels), None
        scores = stats[candidates, -1].astype(float)
        if previous_center is not None:
            offsets = (centers[candidates] - previous_center) / (0.06 * np.hypot(w, h))
            scores /= 1 + (offsets ** 2).sum(axis=1)
    selected = candidates[scores.argmax()]
    selected_pixels=(labels == selected) & ~likely_shadow & (valid>0)
    if select_box is not None:
        # A selected person touching another can form one connected component.
        # Keep only pixels within the identity box (already expanded by the
        # tracker during motion); otherwise the other person joins the trail.
        x0,y0,x1,y1=np.asarray(select_box,float)
        region=np.zeros_like(selected_pixels)
        region[max(0,int(y0)):min(h,int(np.ceil(y1))),
               max(0,int(x0)):min(w,int(np.ceil(x1)))]=True
        selected_pixels &= region
        yy,xx=np.nonzero(selected_pixels)
        if not len(xx):
            return np.zeros_like(pixels),None
        chosen_center=np.array([xx.mean(),yy.mean()],float)
    else:
        chosen_center=centers[selected]
    return selected_pixels.astype(np.uint8)*255, chosen_center
