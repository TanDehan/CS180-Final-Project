import numpy as np
from pathlib import Path
from hpostcards.core import (read_pfm,repair_disparity,scale_scene,render,pose_stats,
                              optimize_amplitude,trajectory,evaluate_reference,load_scene)
from hpostcards.synthetic import synthetic_scene

def test_synthetic_shapes():
    img,d,right=synthetic_scene()
    assert img.shape==right.shape==(440,700,3)
    assert d.shape==(440,700) and d.max()>d.min()

def test_zero_pose_identity():
    img,d,right=synthetic_scene()
    result,holes=render(img,d,0)
    assert np.max(abs(img.astype('int16')-result.astype('int16')))==0
    assert holes.mean()==0

def test_positive_parallax():
    img,d,right=synthetic_scene()
    a=pose_stats(d,0.)
    b=pose_stats(d,0.7)
    assert a.parallax_px==0
    assert b.parallax_px>0
    assert b.hole_fraction>=a.hole_fraction

def test_optimizer_feasible():
    img,d,right=synthetic_scene(1)
    best,curve=optimize_amplitude(d,max_pose=1.,grid_count=11)
    assert len(curve)==11
    assert 0<=best.pose<=1
    assert best.feasible

def test_loop_endpoints():
    path=trajectory(0.7,31)
    assert abs(path[0])<1e-7 and abs(path[-1])<1e-7
    assert abs(path.max()-0.7)<1e-6

def test_reference_metrics_identity():
    img,d,right=synthetic_scene()
    m=evaluate_reference(img,img)
    assert np.isinf(m['psnr']) and abs(m['ssim']-1)<1e-6

def test_scale_disparity():
    img=np.zeros((100,200,3),np.uint8)
    d=np.ones((100,200),np.float32)*40
    out,small,tgt=scale_scene(img,d,100)
    assert out.shape==(50,100,3)
    assert np.allclose(small,20)

def test_pfm(tmp_path):
    a=np.array([[1.,2.],[3.,4.]],dtype=np.float32)
    p=tmp_path/'a.pfm'
    with p.open('wb') as f:
        f.write(b'Pf\n2 2\n-1.0\n')
        np.flipud(a).astype('<f4').tofile(f)
    assert np.array_equal(read_pfm(p),a)

def test_missing_disp_repair():
    d=np.array([[1,1,1],[2,np.inf,2],[3,3,np.nan]],np.float32)
    x=repair_disparity(d)
    assert np.all(np.isfinite(x))
    assert np.all(x>0)
