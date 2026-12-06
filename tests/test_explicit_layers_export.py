import json
from pathlib import Path
import cv2, numpy as np
import pytest
from tests.test_selected_world import scene
from timeweave.layer_diagnostic import export_explicit_layer_diagnostic

def test_new_layer_diagnostic_generates_image_and_report(tmp_path):
    frames,actors,_=scene(n=30)
    others=[]
    for f in frames:
        # Known opponent color in synthetic test frames.
        mask=cv2.inRange(f,np.array([26,28,220],np.uint8),np.array([26,28,220],np.uint8))
        others.append(mask)
    out=export_explicit_layer_diagnostic(frames,actors,others,tmp_path,
                    fps=10,start=.3,end=2.7,world_speed=.1,times='1.5,1.8,2.1,2.4',max_donors=16)
    assert len(out['frames'])==4
    assert (tmp_path/'explicit_layer_comparison.png').is_file()
    assert (tmp_path/'explicit_layer_report.json').is_file()
    png=cv2.imread(str(tmp_path/'explicit_layer_comparison.png'))
    assert png.shape==(4*96,4*160,3)
    assert all(f['status'] in {'layers_generated','needs_more_background','rejected'} for f in out['frames'])
    assert all('world_time' in f or 'reason' in f for f in out['frames'])

@pytest.mark.parametrize('actor_speed', [1., 1.5])
def test_current_server_with_opt_in_diagnostic(tmp_path,monkeypatch,actor_speed):
    import imageio_ffmpeg
    import server
    from tests.test_api import request
    from timeweave import independent
    frames,masks,_=scene(n=30)
    src=tmp_path/'source.mp4'
    writer=imageio_ffmpeg.write_frames(str(src),(160,96),fps=10,
                    pix_fmt_in='bgr24',codec='libx264',macro_block_size=1)
    writer.send(None)
    for f in frames:writer.send(f)
    writer.close()
    class FakeSam:
        def __init__(self,resolution):pass
        def track(self,decoded,seed_at,**kwargs):
            for t,img in decoded:
                g=img[:,:,1].astype(int);b=img[:,:,0].astype(int);r=img[:,:,2].astype(int)
                actor=np.uint8((g>110)&(g>r*1.25)&(g>b*1.15))*255
                opponent=np.uint8((r>140)&(r>g*1.5)&(r>b*1.5))*255
                yield t,img,actor,opponent
    monkeypatch.setattr(independent,'SamTracker',FakeSam)
    monkeypatch.setenv('TIMEWEAVE_EXPLICIT_LAYER_DIAGNOSTIC','1')
    monkeypatch.setenv('TIMEWEAVE_LAYER_TEST_TIMES','1.3,1.5,1.7,2.0')
    res=request('POST','/api/process',data={
        'output_mode':'activation','world_mode':'independent','extraction_model':'sam_fast',
        'quick_preview':'false','subject_points':json.dumps([{'x':.1,'y':.3,'label':1},{'x':.7,'y':.4,'label':0}]),
        'selection_time':'0','clip_mode':'full','world_speed':'.1','actor_speed':str(actor_speed),
        'world_interpolation':'nearest',
    },files={'file':('scene.mp4',src.read_bytes(),'video/mp4')})
    assert res.status_code==200,res.text
    payload=res.json()
    assert payload['actor_speed'] == actor_speed
    assert 'explicit_layer_diagnostic' in payload,payload.get('explicit_layer_diagnostic_error',payload)
    job=payload['job_id']
    img=request('GET',f"/results/{job}/{payload['explicit_layer_diagnostic']}")
    assert img.status_code==200
    assert img.headers['content-type'].startswith('image/')
    assert request('GET',f'/results/{job}/trail.mp4').status_code==200
    assert request('GET',f'/results/{job}/layers_only.mp4').status_code==200
    request('DELETE',f'/api/results/{job}')
