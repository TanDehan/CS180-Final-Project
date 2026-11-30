from pathlib import Path
import cv2
import numpy as np
import pytest
from timeweave.core import load_frames,analyze_frames,select_moments,render_composite,extract_mask,write_result

ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture(scope='module')
def sample():
    f,t,info=load_frames(ROOT/'assets'/'demo_runner.mp4')
    bg,m,w=analyze_frames(f,t)
    return f,t,info,bg,m,w

def test_load_frames(sample):
    f,t,info,*_=sample
    assert len(f)>50 and len(f)==len(t)
    assert f[0].shape[:2]==(360,640)
    assert all(a<b for a,b in zip(t,t[1:]))

def test_segmentation_mask(sample):
    f,t,info,bg,m,w=sample
    msk=extract_mask(f[8],bg)
    assert msk.dtype==np.uint8 and set(np.unique(msk)).issubset({0,255})
    assert np.count_nonzero(msk)>100

def test_options_select_and_count(sample):
    _,_,_,_,moments,_=sample
    for style in ['clean','balanced','dynamic']:
        for method in ['uniform','optimized']:
            s=select_moments(moments,5,style,method)
            assert len(s)==5
            assert len(set(x.frame_index for x in s))==5
            assert [x.time for x in s]==sorted(x.time for x in s)

def test_optimized_improves_overlap_on_demo(sample):
    f,t,info,bg,moments,_=sample
    u=select_moments(moments,5,'balanced','uniform')
    o=select_moments(moments,5,'balanced','optimized')
    _,_,um=render_composite(f,bg,u)
    _,_,om=render_composite(f,bg,o)
    assert om['mean_subject_overlap']<um['mean_subject_overlap']
    assert om['time_span_seconds']>4.0

def test_clickmap_contains_layer_ids(sample):
    frames,t,info,bg,m,w=sample
    s=select_moments(m,5)
    out,click,met=render_composite(frames,bg,s)
    assert out.shape==bg.shape
    assert set(range(1,6)).issubset(set(np.unique(click[:,:,2])))
    assert met['selected_fraction_covered']>0


def test_write_result_has_two_methods(sample,tmp_path):
    frames,t,info,bg,m,w=sample
    data=write_result(tmp_path,frames,bg,m,4,'balanced',info,w)
    assert set(data['methods'])=={'uniform','optimized'}
    assert (tmp_path/'result.json').is_file()
    assert (tmp_path/'optimized_map.png').is_file()


def test_empty_motion_raises():
    img=np.zeros((100,100,3),dtype=np.uint8)
    with pytest.raises(ValueError,match='Not enough moving-subject'):
        analyze_frames([img]*10,[i/10 for i in range(10)])


def test_threshold_monotonic_simple():
    bg=np.zeros((200,200,3),dtype=np.uint8)
    fg=bg.copy();cv2.circle(fg,(100,100),28,(50,50,50),-1)
    assert np.count_nonzero(extract_mask(fg,bg,10))>100
    assert np.count_nonzero(extract_mask(fg,bg,95))==0
