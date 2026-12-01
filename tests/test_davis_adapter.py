from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from scripts.evaluate_davis import load_davis_sequence,evaluate_mask_iou


def test_davis_adapter_palette_masks(tmp_path):
    root=tmp_path/'DAVIS'
    img_dir=root/'JPEGImages'/'480p'/'test-motion'
    msk_dir=root/'Annotations'/'480p'/'test-motion'
    img_dir.mkdir(parents=True);msk_dir.mkdir(parents=True)
    for i in range(12):
        img=np.full((90,160,3),(30,65,90),dtype=np.uint8)
        mask=np.zeros((90,160),np.uint8)
        x=8+i*9
        cv2.rectangle(img,(x,20),(x+13,70),(235,70,30),-1)
        cv2.rectangle(mask,(x,20),(x+13,70),1,-1)
        cv2.imwrite(str(img_dir/f'{i:05d}.jpg'),img)
        Image.fromarray(mask,mode='P').save(msk_dir/f'{i:05d}.png')
    frames,masks,times=load_davis_sequence(root,'test-motion',object_id=1,limit=12,max_width=160)
    assert len(frames)==len(masks)==12
    assert masks[0].sum()>0 and masks[-1].sum()>0
    assert times[4]>times[3]
    metric=evaluate_mask_iou(frames,masks)
    assert 0<=metric['mean_mask_iou']<=1
