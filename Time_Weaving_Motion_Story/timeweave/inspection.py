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

    def write(self, source, background, motion, matte, echoes, composite, details, protection, raw):
        cutout = np.uint8(source * (matte[:, :, None].astype(np.float32) / 255))
        if raw is None:
            raw = np.zeros_like(protection)
        tint = np.zeros_like(source)
        tint[:,:,1] = 255
        weight = protection[:,:,None].astype(np.float32) * (0.48/255)
        overlay = np.uint8(source + weight*(tint.astype(np.float32)-source))
        views = (source, background, motion, cutout, echoes, composite, raw, protection, overlay)
        for i, view in enumerate(views):
            y, x = (i//3)*self.tile_h, (i%3)*self.tile_w
            region = self.canvas[y:y+self.height, x:x+self.width]
            region[:] = view[:, :, None] if view.ndim == 2 else view
        self.writer.send(self.canvas)
        self.details.append(details)
