import subprocess
import cv2
import imageio_ffmpeg
import numpy as np
import pytest
from timeweave.autotune import recommend_speeds
from timeweave.exports import export_segments

@pytest.mark.parametrize('span',[.7,1.,2.2,3.5,4.65,12.])
@pytest.mark.parametrize('motion',[None,.05,.4])
def test_recommendations(span,motion):
    r=recommend_speeds(span,24,motion)
    assert .25<=r['actor_speed']<=4 and 0<r['world_speed']<=1
    assert 1.5<=r['superspeed']<=6 and r['superspeed']>r['actor_speed']
    assert abs(r['actor_speed']/r['world_speed']-10)<.01
    assert r['estimated_replay_seconds']>0
    assert bool(r['warning'])==(motion is None)

@pytest.mark.parametrize('audio',[False,True])
def test_export_segments(tmp_path,audio):
    source=tmp_path/'trail.mp4'; fps=24
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-f','lavfi','-i','testsrc2=size=128x80:rate=24:duration=2']
    if audio: cmd+=['-f','lavfi','-i','sine=frequency=440:duration=2','-c:a','aac']
    subprocess.run(cmd+['-c:v','libx264','-pix_fmt','yuv420p',str(source)],check=True)
    original=source.read_bytes()
    result={'video':'trail.mp4','fps':fps,'frames':48,'superspeed_recovery_start':24/fps,'superspeed_recovery_frames':12,'flash_splice_start':22/fps,'flash_post_frames':2}
    outputs=export_segments(tmp_path,result,'both')
    assert outputs['ghost']['frames']==24 and outputs['speed']['frames']==12
    assert source.read_bytes()==original
    cap=cv2.VideoCapture(str(source)); frames=[]
    while True:
        ok, frame=cap.read()
        if not ok: break
        frames.append(frame)
    cap.release()
    for key,lo,n in [('ghost',0,24),('speed',24,12)]:
        cap=cv2.VideoCapture(str(tmp_path/outputs[key]['video']))
        assert round(cap.get(cv2.CAP_PROP_FRAME_COUNT))==n
        ok,frame=cap.read(); assert ok
        assert np.mean(np.abs(frame.astype(float)-frames[lo].astype(float)))<8
        cap.release()
    assert export_segments(tmp_path,result,'combined')=={}
    result.update(superspeed_recovery_start=None,superspeed_recovery_frames=0)
    assert export_segments(tmp_path,result,'speed')=={}
