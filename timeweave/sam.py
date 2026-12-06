"""Optional SAM 2.1 Tiny video tracking for motion trail cutouts."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .motion import camera_step, scene_discontinuity


CHECKPOINT = Path(__file__).resolve().parents[1] / "models" / "sam2.1_hiera_tiny.pt"
WINDOW_FRAMES = 16
SAM_RESOLUTIONS = {"sam": 1024, "sam_fast": 512}


def _forward_short_opponent_carry(window, masks, *, max_gap=3):
    """Seed the next SAM window when the opponent vanished for 1-3 frames.

    SAM's 16-frame windows otherwise permanently drop object 2 if the last
    frame's opponent mask is empty. Propagate only the last recently observed
    opponent mask; do not invent a person after a longer loss.
    """
    if not window or not masks:
        return None
    last = len(window)-1
    detected = next((i for i in range(last,-1,-1)
                     if masks[i][1] is not None and np.any(masks[i][1])), None)
    if detected is None or last-detected > max_gap:
        return None
    mask = masks[detected][1]
    for i in range(detected+1, last+1):
        previous = cv2.cvtColor(window[i-1][1], cv2.COLOR_BGR2GRAY)
        current = cv2.cvtColor(window[i][1], cv2.COLOR_BGR2GRAY)
        backward = cv2.calcOpticalFlowFarneback(current, previous, None, .5,3,19,3,5,1.1,0)
        h,w = mask.shape
        xx,yy = np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
        mask = cv2.remap(mask,xx+backward[:,:,0],yy+backward[:,:,1],cv2.INTER_NEAREST,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if not np.any(mask):
            return None
    return mask


class SamTracker:
    def __init__(self, image_size=SAM_RESOLUTIONS["sam"]):
        checkpoint = Path(os.environ.get("TIMEWEAVE_SAM_CHECKPOINT", CHECKPOINT)).expanduser()
        if not checkpoint.is_file():
            raise ValueError("SAM 2.1 Tiny checkpoint is missing. See the README for SAM setup.")
        try:
            import torch
            from sam2.build_sam import build_sam2_video_predictor
        except ImportError as exc:
            raise ValueError("Install requirements.txt to use SAM 2.1 Tiny.") from exc
        self.torch = torch
        # The memory attention grid has one cell per 16 input pixels.
        grid = image_size // 16
        overrides = [
            f"model.image_size={image_size}",
            f"model.memory_attention.layer.self_attention.feat_sizes=[{grid},{grid}]",
            f"model.memory_attention.layer.cross_attention.feat_sizes=[{grid},{grid}]",
        ]
        self.predictor = build_sam2_video_predictor(
            "configs/sam2.1/sam2.1_hiera_t.yaml", str(checkpoint),
            device="cuda" if torch.cuda.is_available() else "cpu", apply_postprocessing=False,
            hydra_overrides_extra=overrides,
        )

    def _track_window(self, frames, seed_at, carry, protect_others=False):
        masks = [None] * len(frames)
        # A red negative click can also seed a second, separately tracked
        # person. This preserves the existing one-object tracker by default.
        other_masks = [None] * len(frames) if protect_others else None
        prompt = None
        offset = int(carry is not None)
        if carry is None:
            for start, (time, frame) in enumerate(frames):
                prompt = seed_at(time, frame)
                if prompt is not None:
                    break
            if prompt is None:
                return list(zip(masks, other_masks)) if protect_others else masks
            images = [frame for _, frame in frames[start:]]
        else:
            start = 0
            previous_frame, previous_mask = carry[:2]
            images = [previous_frame] + [frame for _, frame in frames]

        # SAM's JPEG loader is supported across devices. A short window bounds
        # the model's decoded frames and tracking state on longer inputs.
        with TemporaryDirectory() as directory, self.torch.inference_mode():
            for index, frame in enumerate(images):
                if not cv2.imwrite(str(Path(directory) / f"{index:04d}.jpg"), frame,
                                   [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    raise OSError("Could not prepare a frame for SAM.")
            state = self.predictor.init_state(
                video_path=directory, offload_video_to_cpu=True, offload_state_to_cpu=True,
            )
            if carry is None:
                if isinstance(prompt, dict):
                    # SAM supports positive (1) and negative (0) point prompts.
                    # Unlike an auto motion box, this disambiguates two people.
                    self.predictor.add_new_points_or_box(
                        state, frame_idx=0, obj_id=1,
                        points=prompt["points"], labels=prompt["labels"],
                    )
                    if protect_others:
                        negatives = np.asarray(prompt["labels"]) == 0
                        if np.any(negatives):
                            self.predictor.add_new_points_or_box(
                                state, frame_idx=0, obj_id=2,
                                points=np.asarray(prompt["points"])[negatives],
                                labels=np.ones(int(negatives.sum()), np.int32),
                            )
                else:
                    x, y, width, height = cv2.boundingRect(prompt)
                    box = np.array([x, y, x + width, y + height], dtype=np.float32)
                    self.predictor.add_new_points_or_box(state, frame_idx=0, obj_id=1, box=box)
            else:
                self.predictor.add_new_mask(state, frame_idx=0, obj_id=1, mask=previous_mask > 0)
                if protect_others and len(carry) > 2 and carry[2] is not None and carry[2].any():
                    self.predictor.add_new_mask(state, frame_idx=0, obj_id=2, mask=carry[2] > 0)
            for index, object_ids, logits in self.predictor.propagate_in_video(state):
                if index < offset:
                    continue
                target = start + index - offset
                if not protect_others:
                    mask = (logits[0, 0] > 0).cpu().numpy()
                    if mask.any():
                        masks[target] = mask.astype(np.uint8) * 255
                    continue
                # SAM2 returns one mask per object id, not necessarily in the
                # same array order after the tracker carries into a new window.
                for rank, object_id in enumerate(object_ids):
                    mask = (logits[rank, 0] > 0).cpu().numpy()
                    if not mask.any():
                        continue
                    if int(object_id) == 1:
                        masks[target] = mask.astype(np.uint8) * 255
                    elif int(object_id) == 2:
                        other_masks[target] = mask.astype(np.uint8) * 255
        return list(zip(masks, other_masks)) if protect_others else masks

    def track(self, frames, seed_at, *, protect_others=False):
        """Yield each decoded frame and its mask, restarting at hard cuts."""
        window = []
        carry = previous = None
        for time, frame in frames:
            cut = (previous is not None and scene_discontinuity(previous, frame)
                   and camera_step(previous, frame) is None)
            if window and (cut or len(window) == WINDOW_FRAMES):
                masks = self._track_window(window, seed_at, carry, protect_others=True) if protect_others else self._track_window(window, seed_at, carry)
                if protect_others:
                    yield from ((t, image, selected, other) for (t, image), (selected, other) in zip(window, masks))
                    if masks[-1][0] is not None:
                        other_last = masks[-1][1]
                        if other_last is None or not np.any(other_last):
                            other_last = _forward_short_opponent_carry(window, masks)
                        carry = (window[-1][1], masks[-1][0], other_last)
                    else:
                        carry = None
                else:
                    yield from ((t, image, mask) for (t, image), mask in zip(window, masks))
                    carry = (window[-1][1], masks[-1]) if masks[-1] is not None else None
                window = []
            if cut:
                carry = None
            window.append((time, frame))
            previous = frame
        if window:
            masks = self._track_window(window, seed_at, carry, protect_others=True) if protect_others else self._track_window(window, seed_at, carry)
            if protect_others:
                yield from ((t, image, selected, other) for (t, image), (selected, other) in zip(window, masks))
            else:
                yield from ((t, image, mask) for (t, image), mask in zip(window, masks))
