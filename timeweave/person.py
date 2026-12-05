"""Optional full-body person mask refinement for a single moving subject."""
from .matting import refine_cutout
import cv2
import numpy as np


def connected_live_alpha(capture, raw, evidence):
    """Recover supported pixels in raw-person components anchored to the cutout."""
    candidate = (raw >= 145) & ((evidence > 45) | (capture > 100))
    _, labels = cv2.connectedComponents(candidate.astype(np.uint8))
    anchored = np.bincount(labels[capture > 150], minlength=int(labels.max())+1) >= 4
    anchored[0] = False
    recovered = np.uint8(np.clip((raw.astype(np.float32)-145)*255/70, 0, 255))
    return np.maximum(capture, recovered * anchored[labels])


class PersonMatte:
    def __init__(self):
        self.raw = None
        self.model = None
        try:
            from mediapipe.solutions.pose import Pose
        except ImportError:
            try:
                from mediapipe.python.solutions.pose import Pose
            except ImportError:
                return
        self.model = Pose(static_image_mode=True, model_complexity=1,
                          enable_segmentation=True, min_detection_confidence=0.42)

    def close(self):
        if self.model is not None:
            self.model.close()

    def refine(self, frame, mask, background=None, prior=None, target_center=None):
        self.raw = None
        if self.model is None or (not mask.any() and prior is None):
            return mask, False
        evidence = mask if prior is None else np.maximum(mask, prior)
        x, y, w, h = cv2.boundingRect(evidence)
        # Give the detector room to recover feet and hands beyond the motion mask.
        radius = max(32, round(max(h, w) * 1.05))
        height, width = mask.shape
        cx, cy = x + w//2, y + h//2
        if target_center is not None:
            cx, cy = map(lambda a: int(round(a)), target_center)
            # The explicit target must be the only possible MediaPipe input.
            # Running whole-scene Pose first can lock onto the wrong person.
            radius = max(26, round(max(h, w) * 0.75))
        roi = np.s_[max(0,cy-radius):min(height,cy+radius),
                    max(0,cx-radius):min(width,cx+radius)]
        # Embedded portrait clips can have more black border than scene area.
        # A second view of the active picture also recovers poorly seeded crops.
        active = np.any(frame.max(axis=2) > 16, axis=0)
        columns = np.flatnonzero(active)
        if not len(columns):
            return mask, False
        scene = np.s_[:, columns[0]:columns[-1]+1]
        for region in ((roi,) if target_center is not None else (scene, roi)):
            detection = self.model.process(cv2.cvtColor(frame[region], cv2.COLOR_BGR2RGB))
            if detection.segmentation_mask is None:
                continue
            probability = detection.segmentation_mask
            person = probability > 0.48
            # Cropped detector views can confidently end a person's legs at the
            # edge of the crop. A partial rectangle cannot serve as a trail pose.
            if region is roi and any((person[0].any(), person[-1].any(),
                                      person[:, 0].any(), person[:, -1].any())):
                continue
            landmarks = detection.pose_landmarks.landmark
            bottom = np.flatnonzero(person.any(axis=1))
            feet = [landmarks[i].y for i in (27,28,29,30) if landmarks[i].visibility > 0.45]
            if feet and (not len(bottom) or bottom[-1] / person.shape[0] < max(feet) - 0.07):
                continue
            motion = evidence[region] > 40
            common = np.count_nonzero(person & motion)
            if common < 12 or common < 0.13 * person.sum() or common < 0.09 * motion.sum():
                continue
            # Keep confident segmentation close to the detected body. Dark cars
            # behind a runner can otherwise become horizontal extensions of a limb.
            rh, rw = person.shape
            joints = np.array([(round(p.x*rw), round(p.y*rh)) for p in landmarks])
            if np.max(np.abs(joints)) > 4*max(rh,rw):
                continue
            scale = max(12, np.ptp(joints[[0,11,12,23,24,27,28],1]))
            envelope = np.zeros(person.shape, np.uint8)
            cv2.fillConvexPoly(envelope, cv2.convexHull(joints[[11,12,23,24]].astype(np.int32)), 255)
            for a,b in ((0,11),(0,12),(11,13),(13,15),(12,14),(14,16),
                        (23,25),(25,27),(24,26),(26,28),(27,31),(28,32)):
                cv2.line(envelope, tuple(joints[a]), tuple(joints[b]), 255, max(3,round(scale*.12)))
            radius = max(2,round(scale*.04))
            envelope = cv2.dilate(envelope, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                   (2*radius+1,2*radius+1)))
            self.raw = np.zeros_like(mask)
            self.raw[region] = np.uint8(np.clip(probability,0,1)*255)
            probability = np.minimum(probability, cv2.GaussianBlur(envelope,(3,3),0)/255)
            alpha = np.zeros_like(mask)
            alpha[region] = np.uint8(np.clip((probability - 0.23) / 0.54, 0, 1) * 255)
            if background is not None:
                body_zone = np.zeros_like(mask)
                body_zone[region] = envelope
                alpha = refine_cutout(frame,background,alpha,mask,prior,body_zone)
                # A color match may connect a nearby car to a shirt. Permit
                # edge refinement only close to semantic person evidence.
                pad = max(1,min(4,round(scale*0.022)))
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*pad+1,2*pad+1))
                support = cv2.dilate(np.uint8(probability>0.20),kernel)
                alpha[region] *= support
                alpha[body_zone==0] = 0
            return alpha, True
        return mask, False
