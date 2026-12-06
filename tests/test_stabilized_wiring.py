"""Renderer/export wiring check using a known-good repair; not a SAM-quality claim."""
from types import SimpleNamespace
import cv2
import numpy as np
import timeweave.independent as independent
from tests.test_selected_world import scene


def test_validated_patch_survives_encoded_export(tmp_path,monkeypatch):
    frames,masks,_ = scene(n=34)
    others=[np.zeros_like(m) for m in masks]
    others[17][30:42,20:25] = 255
    class KnownPatch:
        def __init__(self,frames,masks,opponents,fps):
            self.refs=[SimpleNamespace(frame_index=17)]
            self.window=0
        def repair(self,j):
            original=masks[j].copy()
            image=frames[j].astype(np.float32).copy()
            patch=np.zeros_like(original)
            patch[36:40,19:23]=255
            original[patch>0]=255
            image[patch>0]=(105,117,128)
            return original,image,patch
    monkeypatch.setattr(independent,'StabilizedCutout',KnownPatch)
    result=independent.render_selected_from_arrays(
        frames,masks,tmp_path/'render.mp4',fps=10,count=8,start=.3,end=3.,
        occluder_masks=others,world_speed=.1,world_interpolation='nearest',
        coverage_threshold=0.,diagnostic_path=tmp_path/'layers.mp4')
    assert result['stabilized_cutout_anchor_frames']==[17]
    assert result['stabilized_cutout_repaired_frames']==1
    assert result['stabilized_cutout_repaired_pixels']==16
    for path in ('render.mp4','layers.mp4'):
        cap=cv2.VideoCapture(str(tmp_path/path))
        try:
            assert cap.isOpened()
            assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==34
        finally:cap.release()
