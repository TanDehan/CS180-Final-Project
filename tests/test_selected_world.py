"""Test the new path using known moving-person masks, independent of optional SAM install."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from timeweave.independent import (
    validate_prompt, prompt_at, clean_plate, render_selected_from_arrays,
    world_time, world_mix,
)


def scene(n=30, w=160, h=96):
    rng = np.random.default_rng(404)
    # Static richly textured scene that ORB can align, with selected actor
    # traveling and second person punching in a different part of frame.
    wall = rng.integers(60, 100, (h,w,3), dtype=np.uint8)
    frames, masks = [], []
    for i in range(n):
        img = wall.copy()
        # Other person is never excluded from the scene plate.
        p_x = 102 + round(10 * np.sin(i * .22))
        cv2.rectangle(img,(p_x,23),(p_x+18,78),(26,28,220),-1)
        x = 6 + i*2
        mask = np.zeros((h,w),np.uint8)
        cv2.rectangle(mask,(x,17),(x+15,68),255,-1)
        img[mask>0] = (180,225,120)
        frames.append(img)
        masks.append(mask)
    return frames,masks,wall


def test_prompt_point_validation_and_coordinates():
    points=validate_prompt([{'x':.4,'y':.2,'label':1},{'x':.9,'y':.2,'label':0}])
    prompt=prompt_at(points,0,np.zeros((101,201,3),np.uint8))
    np.testing.assert_allclose(prompt['points'][0],[80,20])
    assert prompt['labels'].tolist()==[1,0]
    for bad in ([],[{'x':.4,'y':.2,'label':0}],[{'x':1.2,'y':.5,'label':1}]):
        with pytest.raises(ValueError):validate_prompt(bad)


def test_clean_background_excludes_only_selected_person():
    frames,masks,wall=scene()
    anchor=14
    result=clean_plate(frames,masks,anchor,radius=25,max_neighbors=26)
    # There are unobstructed, observed wall pixels from other frames.
    assert result.coverage>.85, result.coverage
    x=6+anchor*2+7
    assert np.mean(np.abs(result.image[20:22,x].astype(float)-wall[20:22,x]))<2
    # Puncher, not being selected, remains in the world anchor image.
    p_x=102+round(10*np.sin(anchor*.22))
    assert tuple(result.image[50,p_x+5])==(26,28,220)


@pytest.mark.parametrize('actor_speed', [1., 2.])
def test_failed_reconstruction_does_not_invent_hidden_wall(tmp_path, actor_speed):
    frames,masks,wall=scene(n=12)
    # Chosen actor never leaves their position. That wall was not observed.
    for i,frame in enumerate(frames):
        frames[i]=frame.copy()
        masks[i][:]=0
        masks[i][18:75,10:34]=255
        frames[i][18:75,10:34]=(180,225,120)
    plate=clean_plate(frames,masks,6,max_neighbors=10)
    assert plate.coverage < .2
    result=render_selected_from_arrays(frames,masks,tmp_path/'fallback.mp4',10,
                                        start=.1,end=1.0,world_speed=.2,actor_speed=actor_speed)
    assert result['world_speed_applied']==actor_speed
    assert result['world_warning']
    assert (tmp_path/'fallback.mp4').stat().st_size>1000


def test_independent_timelines_and_render_real_mp4(tmp_path):
    frames,masks,wall=scene()
    assert world_time(2.0,.3,2.7,.2)<2.0
    assert world_mix(1.5,.3,2.7)>.9
    result=render_selected_from_arrays(frames,masks,tmp_path/'selected.mp4',10,
                                        count=5,start=.3,end=2.7,world_speed=.2)
    assert result['frames']==30
    assert result['world_speed_applied']==.2, result['world_warning']
    cap=cv2.VideoCapture(str(tmp_path/'selected.mp4'))
    ok,first=cap.read(); assert ok
    assert round(cap.get(cv2.CAP_PROP_FPS))==10
    for i in range(14):ok,mid=cap.read()
    cap.release()
    assert ok and mid.shape==frames[0].shape
    # Original-color live actor at its ORIGINAL time (frame 14), rather than
    # at the world time (~frame 5). R/G/B are distorted slightly by H264.
    x=6+14*2+7
    np.testing.assert_allclose(mid[40,x],[180,225,120],atol=17)


def test_api_independent_dispatch_and_validation(monkeypatch,tmp_path):
    import server
    from tests.test_api import request
    calls=[]
    def fake_selected(src,out,**kwargs):
        calls.append(kwargs)
        out.mkdir(parents=True,exist_ok=True)
        (out/'trail.mp4').write_bytes(b'SELECTED')
        (out/'stages.mp4').write_bytes(b'STAGES')
        return {'video':'trail.mp4','duration':1.,'peak_visible_afterimages':2,
                'inspection':{'video':'stages.mp4'},'sam_resolution':512}
    def forbidden(*args,**kwargs):
        raise AssertionError('Independent selected world cannot run a separate superspeed pass.')
    monkeypatch.setattr(server,'process_selected_activation',fake_selected)
    monkeypatch.setattr(server,'process_dual_trail_video',forbidden)
    payload={'output_mode':'activation','world_mode':'independent','extraction_model':'sam_fast',
             'subject_points':json.dumps([{'x':.25,'y':.5,'label':1}]),
             'world_speed':'.2','selection_time':'0'}
    r=request('POST','/api/process',data=payload,files={'file':('test.mp4',b'mock-mp4-data'*20)})
    assert r.status_code==200,r.text
    assert len(calls)==1 and calls[0]['points'][0]['x']==.25
    assert calls[0]['world_speed']==.2
    job=r.json()['job_id']
    try:
        assert request('GET',f'/results/{job}/trail.mp4').status_code==200
        assert request('GET',f'/results/{job}/superspeed.mp4').status_code==404
    finally:
        request('DELETE',f'/api/results/{job}')
    payload['subject_points']='[]'
    r=request('POST','/api/process',data=payload,files={'file':('test.mp4',b'mock-mp4-data'*20)})
    assert r.status_code==400
    payload['subject_points']=json.dumps([{'x':.25,'y':.5,'label':1}])
    payload['output_mode']='both'
    r=request('POST','/api/process',data=payload,files={'file':('test.mp4',b'mock-mp4-data'*20)})
    assert r.status_code==400


def test_selection_ui_and_fast_preview_really_reduces_frames(tmp_path):
    import server
    html=(Path(server.WEB)/'video.html').read_text()
    js=(Path(server.WEB)/'subject-picker.js').read_text()
    for key in ('selectionCanvas','worldMode','worldSpeed','quickPreview','clipStart','clipEnd'):
        assert f'id="{key}"' in html
    assert 'contextmenu' in js and 'subject_points' in js
    source=server.ROOT/'assets'/'demo_runner.mp4'
    dest=tmp_path/'quick.mp4'
    server.quick_clip(source,dest,start=0,end=1.0)
    cap=cv2.VideoCapture(str(dest))
    assert 10<=cap.get(cv2.CAP_PROP_FPS)<=12.5
    assert max(cap.get(cv2.CAP_PROP_FRAME_WIDTH),cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) <= 362
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT)<=14
    cap.release()


def test_full_selected_subject_pipeline_with_simulated_sam(monkeypatch,tmp_path):
    """Create source video, exercise tracking/plates/stages/remux end-to-end."""
    from timeweave import independent
    import imageio_ffmpeg
    frames,masks,_=scene(n=30)
    source=tmp_path/'two_people_input.mp4'
    writer=imageio_ffmpeg.write_frames(str(source),(160,96),fps=10,
                                        codec='libx264',pix_fmt_in='bgr24',macro_block_size=1)
    writer.send(None)
    for frame in frames:
        writer.send(frame)
    writer.close()
    seeded=[]
    class FakeSam:
        def __init__(self,resolution):
            assert resolution==512
        def track(self, decoded, seed_at):
            for i,(t,frame) in enumerate(decoded):
                prompt=seed_at(t,frame) if i==0 else None
                if prompt is not None: seeded.append(prompt)
                # This controlled synthetic actor is uniquely colored.
                mask=( (frame[:,:,1]>160)&(frame[:,:,0]>100)&(frame[:,:,2]<160)).astype(np.uint8)*255
                yield t,frame,mask
    monkeypatch.setattr(independent,'SamTracker',FakeSam)
    result=independent.process_selected_activation(source,tmp_path/'out',
        points=[{'x':.10,'y':.30,'label':1}],extraction_model='sam_fast',
        seed_time=0.,count=6,quick_preview=True,world_speed=.2)
    assert seeded and seeded[0]['labels'].tolist()==[1]
    assert result['frames']>=28
    assert result['world_speed_applied']==.2, result['world_warning']
    assert result['sam_matte_frames']>=28
    assert result['inspection']['frames']
    assert (tmp_path/'out'/'trail.mp4').stat().st_size>1200
    assert (tmp_path/'out'/'stages.mp4').stat().st_size>1200
    cap=cv2.VideoCapture(str(tmp_path/'out'/'trail.mp4'))
    ok,output=cap.read(); cap.release()
    assert ok and output.shape[:2]==(96,160)


def test_highlight_detects_action_interval(tmp_path):
    from timeweave.highlight import suggest_highlight
    import imageio_ffmpeg
    rng=np.random.default_rng(23)
    wall=rng.integers(50,200,(96,160,3),dtype=np.uint8)
    file=tmp_path/'long.mp4'
    writer=imageio_ffmpeg.write_frames(str(file),(160,96),fps=10,
                                        codec='libx264',pix_fmt_in='bgr24',macro_block_size=1)
    writer.send(None)
    for i in range(120):
        frame=wall.copy()
        if 65<=i<100:
            x=30+(i-65)*2
            cv2.rectangle(frame,(x,26),(x+14,70),(20,180,250),-1)
        writer.send(frame)
    writer.close()
    begin,end=suggest_highlight(file,length=5)
    assert 2 <= begin <= 7.5,(begin,end)
    assert end-begin==pytest.approx(5,abs=.15)
    selected_begin,selected_end=suggest_highlight(file,length=5,around=7.0)
    assert selected_begin<=7.0<=selected_begin+1.0


def test_sam_positive_negative_prompt_integration(monkeypatch):
    """Check SAM2 predictor API receives click labels, not an auto motion box."""
    import contextlib
    from timeweave.sam import SamTracker
    class Torch:
        @staticmethod
        def inference_mode():return contextlib.nullcontext()
    class Predictor:
        def __init__(self):self.seeded=None
        def init_state(self,**kwargs):return 'state'
        def add_new_points_or_box(self,state,frame_idx,obj_id,points=None,labels=None,box=None):
            self.seeded=(points,labels,box)
        def propagate_in_video(self,state):
            class FakeLogits:
                def __getitem__(self,key):return self
                def __gt__(self,v):return self
                def cpu(self):return self
                def numpy(self):return np.ones((32,48),dtype=bool)
            yield 0,None,FakeLogits()
    tracker=SamTracker.__new__(SamTracker)
    tracker.torch=Torch
    tracker.predictor=Predictor()
    frame=np.zeros((32,48,3),np.uint8)
    prompts=[{'x':.25,'y':.4,'label':1},{'x':.8,'y':.4,'label':0}]
    output=tracker._track_window([(0.,frame)],lambda t,img: prompt_at(prompts,t,img),None)
    assert output[0].shape==(32,48)
    xy,labels,box=tracker.predictor.seeded
    assert labels.tolist()==[1,0] and box is None
    assert xy.shape==(2,2)


def test_subject_mask_preview_endpoint_with_fake_sam(monkeypatch,tmp_path):
    import server
    import timeweave.sam
    from tests.test_api import request
    class FakeTracker:
        def __init__(self,image_size):assert image_size==512
        def _track_window(self,frames,seed_at,carry,protect_others=False):
            t,frame=frames[0]
            prompt=seed_at(t,frame)
            assert prompt['labels'].tolist()==[1,0]
            mask=np.zeros(frame.shape[:2],np.uint8)
            cv2.circle(mask,tuple(np.round(prompt['points'][0]).astype(int)),12,255,-1)
            other=np.zeros_like(mask)
            cv2.circle(other,tuple(np.round(prompt['points'][1]).astype(int)),12,255,-1)
            return [(mask,other)] if protect_others else [mask]
    monkeypatch.setattr(timeweave.sam,'SamTracker',FakeTracker)
    points=[{'x':.35,'y':.4,'label':1},{'x':.7,'y':.4,'label':0}]
    response=request('POST','/api/subject-preview',data={
        'use_demo':'true','subject_points':json.dumps(points),
        'selection_time':'0','extraction_model':'sam_fast'})
    assert response.status_code==200,response.text[:250]
    assert response.headers['content-type']=='image/png'
    overlay=cv2.imdecode(np.frombuffer(response.content,np.uint8),cv2.IMREAD_COLOR)
    assert overlay is not None and overlay.ndim==3
    assert float(response.headers['x-subject-coverage'])>0
    assert float(response.headers['x-opponent-coverage'])>0


def test_missing_actor_mask_cannot_delete_live_subject(tmp_path):
    frames,masks,_=scene()
    masks[15][:]=0
    result=render_selected_from_arrays(frames,masks,tmp_path/'gap.mp4',10,
                                        count=5,start=.3,end=2.7,world_speed=.2)
    cap=cv2.VideoCapture(str(tmp_path/'gap.mp4'))
    for j in range(16):ok,img=cap.read()
    cap.release()
    assert ok
    # On the detection miss, source color is used instead of a frozen plate
    # that would swallow the selected actor entirely.
    x=6+15*2+7
    np.testing.assert_allclose(img[40,x],frames[15][40,x],atol=20)


def test_real_api_clip_pipeline_using_fake_sam(monkeypatch,tmp_path):
    import server
    from timeweave import independent
    from tests.test_api import request
    import imageio_ffmpeg
    frames,masks,_=scene(n=30)
    path=tmp_path/'api_source.mp4'
    writer=imageio_ffmpeg.write_frames(str(path),(160,96),fps=10,pix_fmt_in='bgr24',
                                        codec='libx264',macro_block_size=1)
    writer.send(None)
    for frame in frames:writer.send(frame)
    writer.close()
    class MockSam:
        def __init__(self,resolution):assert resolution==512
        def track(self,decoded,seed_at):
            seeded=False
            for t,frame in decoded:
                p=seed_at(t,frame)
                if p is not None:seeded=True
                m=((frame[:,:,1]>160)&(frame[:,:,0]>100)&(frame[:,:,2]<160)).astype(np.uint8)*255
                yield t,frame,m if seeded else None
    monkeypatch.setattr(independent,'SamTracker',MockSam)
    form={'output_mode':'activation','world_mode':'independent',
          'subject_points':json.dumps([{'x':.1,'y':.3,'label':1}]),
          'extraction_model':'sam_fast','world_speed':'.2',
          'clip_mode':'highlight','quick_preview':'true','selection_time':'0'}
    response=request('POST','/api/process',data=form,
                     files={'file':('api_source.mp4',path.read_bytes(),'video/mp4')})
    assert response.status_code==200,response.text[:400]
    data=response.json()
    job=data['job_id']
    try:
        assert data['auto_highlight'] is True
        assert data['world_speed_applied']==.2,data['world_warning']
        assert data['quick_preview'] is True
        assert data['sam_matte_frames']>=25
        assert request('GET',f'/results/{job}/trail.mp4').status_code==200
        assert request('GET',f'/results/{job}/stages.mp4').status_code==200
        assert request('GET',f'/results/{job}/superspeed.mp4').status_code==404
    finally:
        request('DELETE',f'/api/results/{job}')


def test_selected_actor_preview_route_exists_and_ui_explains_selection():
    # This catches the missing backend route that a mock preview success test alone misses.
    from tests.test_api import request
    health = request('GET', '/api/health')
    assert health.status_code == 200
    assert health.json()['capabilities']['subject_preview'] is True
    # A valid route rejects a non-SAM model with 400, not "Not Found" (404).
    response = request('POST', '/api/subject-preview', data={'extraction_model': 'default'})
    assert response.status_code == 400, response.text
    home = request('GET', '/').text
    assert 'id="subjectModeRow"' in home
    assert 'Shift-click adds a positive point' in home
    js = request('GET', '/web/subject-picker.js').text
    assert "if (label === 1 && !addPositive) points = []" in js
    assert "response.status === 404" in js
