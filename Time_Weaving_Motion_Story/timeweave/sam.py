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


class SamTracker:
    def __init__(self, image_size=SAM_RESOLUTIONS["sam"]):
        checkpoint = Path(os.environ.get("TIMEWEAVE_SAM_CHECKPOINT", CHECKPOINT)).expanduser()
        if not checkpoint.is_file():
            raise ValueError("SAM 2.1 Tiny checkpoint is missing. See the README for SAM setup.")
        try:
            import torch
            from sam2.build_sam import build_sam2_video_predictor
        except ImportError as exc:
            raise ValueError("Install requirements-sam.txt to use SAM 2.1 Tiny.") from exc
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

    def _track_window(self, frames, seed_at, carry):
        masks = [None] * len(frames)
        prompt = None
        offset = int(carry is not None)
        if carry is None:
            for start, (time, frame) in enumerate(frames):
                prompt = seed_at(time, frame)
                if prompt is not None:
                    break
            if prompt is None:
                return masks
            images = [frame for _, frame in frames[start:]]
        else:
            start = 0
            previous_frame, previous_mask = carry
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
                x, y, width, height = cv2.boundingRect(prompt)
                box = np.array([x, y, x + width, y + height], dtype=np.float32)
                self.predictor.add_new_points_or_box(state, frame_idx=0, obj_id=1, box=box)
            else:
                self.predictor.add_new_mask(state, frame_idx=0, obj_id=1, mask=previous_mask > 0)
            for index, _, logits in self.predictor.propagate_in_video(state):
                if index >= offset:
                    mask = (logits[0, 0] > 0).cpu().numpy()
                    if mask.any():
                        masks[start + index - offset] = mask.astype(np.uint8) * 255
        return masks

    def track(self, frames, seed_at):
        """Yield each decoded frame and its mask, restarting at hard cuts."""
        window = []
        carry = previous = None
        for time, frame in frames:
            cut = (previous is not None and scene_discontinuity(previous, frame)
                   and camera_step(previous, frame) is None)
            if window and (cut or len(window) == WINDOW_FRAMES):
                masks = self._track_window(window, seed_at, carry)
                yield from ((t, image, mask) for (t, image), mask in zip(window, masks))
                carry = (window[-1][1], masks[-1]) if masks[-1] is not None else None
                window = []
            if cut:
                carry = None
            window.append((time, frame))
            previous = frame
        if window:
            masks = self._track_window(window, seed_at, carry)
            yield from ((t, image, mask) for (t, image), mask in zip(window, masks))
