"""Store synchronized views of the actual arrays used by the renderer."""
import cv2
import imageio_ffmpeg
import numpy as np


class StageRecorder:
    def __init__(self, destination, width, height, fps):
        # Even tile boundaries keep adjacent views on separate chroma samples.
        self.width = width
        self.height = height
        self.tile_w = width + width % 2
        self.tile_h = height + height % 2
        self.canvas = np.zeros((self.tile_h*3, self.tile_w*3, 3), np.uint8)
        self.writer = imageio_ffmpeg.write_frames(
            str(destination), (self.canvas.shape[1], self.canvas.shape[0]),
            fps=fps, pix_fmt_in="bgr24", codec="libx264", macro_block_size=1,
            output_params=["-crf","17","-preset","veryfast","-threads","2",
                           "-g","15","-movflags","+faststart"])
        self.details = []

    def write(self, source, background, motion, matte, echoes, composite, details, protection, raw, *, opponent=None, overlay_source=None, source_contact=None):
        cutout = np.uint8(source * (matte[:, :, None].astype(np.float32) / 255))
        if raw is None:
            raw = np.zeros_like(protection)
        tint = np.zeros_like(source)
        tint[:,:,1] = 255
        weight = protection[:,:,None].astype(np.float32) * (0.48/255)
        overlay = np.uint8(source + weight*(tint.astype(np.float32)-source))
        if opponent is not None:
            # Independent World: green = live 1x actor, red = slowed opponent,
            # magenta = source-time hand-exclusion, yellow = overlapping layers.
            backdrop = composite if overlay_source is None else overlay_source
            red = opponent.astype(np.float32)/255.0
            green = protection.astype(np.float32)/255.0
            preview = backdrop.astype(np.float32)
            red_tint = np.array([40, 50, 255], np.float32)
            green_tint = np.array([40, 240, 40], np.float32)
            yellow_tint = np.array([20, 240, 245], np.float32)
            both = (red > .5) & (green > .5)
            for mask, color in ((red > .5, red_tint), (green > .5, green_tint), (both, yellow_tint)):
                preview[mask] = .40*preview[mask] + .60*color
            if source_contact is not None:
                # This is *not* a world foreground: show the local area where
                # ghosts are suppressed because of source-time hand occlusion.
                local = (source_contact > 50) & ~(green > .5) & ~(red > .5)
                magenta_tint = np.array([225, 55, 220], np.float32)
                preview[local] = .36*preview[local] + .64*magenta_tint
            overlay = np.uint8(np.clip(preview, 0,255))
        views = (source, background, motion, cutout, echoes, composite, raw, protection, overlay)
        for i, view in enumerate(views):
            y, x = (i//3)*self.tile_h, (i%3)*self.tile_w
            region = self.canvas[y:y+self.height, x:x+self.width]
            region[:] = view[:, :, None] if view.ndim == 2 else view
        self.writer.send(self.canvas)
        self.details.append(details)
