"""Verify the optional no-ghost video is a controlled A/B, not a second retiming path."""
from pathlib import Path
import cv2
import numpy as np
from tests.test_selected_world import scene
from timeweave.independent import render_selected_from_arrays


def _decode(path):
    cap=cv2.VideoCapture(str(path))
    out=[]
    try:
        while True:
            ok, frame=cap.read()
            if not ok: break
            out.append(frame)
    finally:
        cap.release()
    return np.array(out)


def test_ghostless_diagnostic_keeps_original_output_bitwise(tmp_path):
    frames, masks, _ = scene()
    original=tmp_path/'old_like.mp4'
    updated=tmp_path/'normal.mp4'
    layers=tmp_path/'layers_only.mp4'
    cfg=dict(count=5, start=.3, end=2.7, world_speed=.2,
             world_interpolation='nearest')
    without=render_selected_from_arrays(frames,masks,original,10,**cfg)
    with_diag=render_selected_from_arrays(frames,masks,updated,10,
                     diagnostic_path=layers,**cfg)
    assert with_diag['diagnostic_video']=='layers_only.mp4'
    assert without['world_speed_applied']==with_diag['world_speed_applied']==.2
    assert without['peak_visible_afterimages']==with_diag['peak_visible_afterimages']
    a,b,c=map(_decode,(original,updated,layers))
    assert a.shape == b.shape == c.shape == (30,96,160,3)
    # The main output must be independent of the diagnostic encoder.
    np.testing.assert_array_equal(a,b)
    # Diagnostic still shows the same fast-time actor pixel content.
    for i in range(9,24):
        x=6+i*2+7
        np.testing.assert_allclose(c[i,40,x],a[i,40,x],atol=13)
    # The two videos intentionally differ outside the actor where ghosts exist.
    assert np.abs(a[18].astype(float)-c[18].astype(float)).mean() > .1
    assert max(np.abs(c[18,40,6+18*2+7].astype(int)-frames[18][40,6+18*2+7].astype(int))) < 18


def test_ghostless_video_with_opponent_and_source_time_arm(tmp_path):
    frames,masks,_=scene(n=30)
    other_masks=[]
    for i,img in enumerate(frames):
        other=cv2.inRange(img,np.array([26,28,220],np.uint8),np.array([26,28,220],np.uint8))
        if 16<=i<=20:
            x=6+2*i
            # Draw an arm across the actor's torso: the mask becomes visibly incomplete.
            cv2.line(img,(x-5,35),(x+22,51),(26,28,220),thickness=6)
            cv2.line(other,(x-5,35),(x+22,51),255,thickness=6)
            cv2.line(masks[i],(x-5,35),(x+22,51),0,thickness=6)
        other_masks.append(other)
    output=tmp_path/'with_ghosts.mp4'
    diagnostic=tmp_path/'without_ghosts.mp4'
    result=render_selected_from_arrays(frames,masks,output,10,count=5,
          start=.3,end=2.7,world_speed=.2,occluder_masks=other_masks,
          diagnostic_path=diagnostic)
    normal, plain=map(_decode,(output,diagnostic))
    assert normal.shape==plain.shape
    assert result['diagnostic_video']=='without_ghosts.mp4'
    # Retiming and opponent protection metadata survives the new video.
    assert result['world_speed_applied']==.2
    assert result['opponent_protection_frames']>0
    # Both are valid encoded videos of the same temporal length.
    assert len(normal)==len(frames)
    assert normal.dtype==plain.dtype==np.uint8
    assert np.abs(normal[18].astype(int)-plain[18].astype(int)).sum()>100


def test_ui_links_diagnostic_without_custom_server_patch():
    root=Path(__file__).resolve().parents[1]
    html=(root/'web/video.html').read_text()
    js=(root/'web/video.js').read_text()
    assert 'id="layersOnlyPreview"' in html
    assert 'id="layersOnlyOutput"' in html
    assert 'diagnostic_video' in js
    assert 'Maximum afterimages' in html
    assert 'server.py' in str(root/'server.py')


def test_current_server_end_to_end_with_fake_sam(tmp_path, monkeypatch):
    """Exercise upload, JSON response, actual FFmpeg output, and static download."""
    import json
    import imageio_ffmpeg
    import server
    from tests.test_api import request
    from timeweave import independent
    frames, masks, _ = scene(n=30)
    source=tmp_path/'upload.mp4'
    writer=imageio_ffmpeg.write_frames(str(source),(160,96),fps=10,
                  codec='libx264',pix_fmt_in='bgr24',macro_block_size=1)
    writer.send(None)
    for frame in frames: writer.send(frame)
    writer.close()
    class FakeSam:
        def __init__(self, resolution):
            assert resolution==512
        def track(self, decoded, seed_at, **kwargs):
            for t,frame in decoded:
                mask=((frame[:,:,1]>160)&(frame[:,:,0]>100)&(frame[:,:,2]<160)).astype(np.uint8)*255
                yield (t,frame,mask)
    monkeypatch.setattr(independent,'SamTracker',FakeSam)
    response=request('POST','/api/process',data={
        'output_mode':'activation', 'world_mode':'independent',
        'extraction_model':'sam_fast', 'quick_preview':'false',
        'subject_points':json.dumps([{'x':.1,'y':.3,'label':1}]),
        'selection_time':'0', 'clip_mode':'full', 'world_speed':'.2',
        'world_interpolation':'nearest',
    },files={'file':('scene.mp4',source.read_bytes(),'video/mp4')})
    assert response.status_code == 200, response.text
    payload=response.json()
    assert payload['video']=='trail.mp4'
    assert payload['diagnostic_video']=='layers_only.mp4'
    assert payload['world_speed_applied']==.2
    assert request('GET',f"/results/{payload['job_id']}/layers_only.mp4").status_code==200
    assert request('GET',f"/results/{payload['job_id']}/trail.mp4").status_code==200
    assert request('DELETE',f"/api/results/{payload['job_id']}").status_code==200
