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
        self.canvas = np.zeros((self.tile_h*2, self.tile_w*3, 3), np.uint8)
        self.writer = imageio_ffmpeg.write_frames(
            str(destination), (self.canvas.shape[1], self.canvas.shape[0]),
            fps=fps, pix_fmt_in="bgr24", codec="libx264", macro_block_size=1,
            output_params=["-crf","17","-preset","veryfast","-threads","2",
                           "-g","15","-movflags","+faststart"])
        self.details = []

    def write(self, source, background, motion, matte, echoes, composite, details):
        cutout = np.uint8(source * (matte[:, :, None].astype(np.float32) / 255))
        views = (source, background, motion, cutout, echoes, composite)
        for i, view in enumerate(views):
            y, x = (i//3)*self.tile_h, (i%3)*self.tile_w
            region = self.canvas[y:y+self.height, x:x+self.width]
            region[:] = view[:, :, None] if view.ndim == 2 else view
        self.writer.send(self.canvas)
        self.details.append(details)
