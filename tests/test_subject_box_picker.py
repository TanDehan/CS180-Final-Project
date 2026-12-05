"""Manual subject selection should be spatially explicit and previewable."""
import cv2
import numpy as np
from fastapi.testclient import TestClient

from server import app, validate_target
from timeweave.target import TargetPath
from timeweave.motion import subject_mask
from timeweave.video import sam_seed


def scene(index=0, still_right=False):
    bg = np.full((120,220,3),(65,78,92),dtype=np.uint8)
    frame = bg.copy()
    # A distractor on the left which is substantially larger.
    cv2.rectangle(frame,(12+2*index,20),(52+2*index,104),(10,45,225),-1)
    # Boxed smaller target on right, stationary at the selected frame.
    xx = 154 if still_right else 136+3*index
    cv2.rectangle(frame,(xx,35),(xx+19,95),(235,110,25),-1)
    return frame,bg


class FakePath:
    def __init__(self, still_right=False):
        self.frames=[scene(i,still_right)[0] for i in range(12)]
        self.shots=[0]*len(self.frames)
        self.poses=[np.eye(3)]*len(self.frames)
    def background(self,index):
        return scene(index)[1],np.ones(self.frames[0].shape[:2],np.uint8)


def test_explicit_box_stays_with_smaller_subject():
    path=FakePath()
    time=6/12
    x0,y0,x1,y1=(152/220,27/120,185/220,103/120)
    target=TargetPath(path,np.arange(12)/12,25, (x0+x1)/2,(y0+y1)/2,time,x0,y0,x1,y1)
    assert target.user_box
    for i in (4,6,8):
        center=target.center_for_anchor(i)
        bbox=target.box_for_anchor(i)
        assert center is not None and center[0]>130
        assert bbox[0]>110
    bg,valid=path.background(6)
    mask,_=subject_mask(path.frames[6],bg,valid,25,select_center=target.center_for_anchor(6),
                        select_box=target.box_for_anchor(6),strict=True)
    assert mask[50,25] == 0


def test_selected_box_can_anchor_a_person_not_moving():
    path=FakePath(still_right=True)
    x0,y0,x1,y1=(149/220,30/120,179/220,105/120)
    target=TargetPath(path,np.arange(12)/12,25,(x0+x1)/2,(y0+y1)/2,.5,x0,y0,x1,y1)
    assert target.user_box and target.center_for_anchor(6)[0]>145
    assert target.box_for_anchor(6)[2] < 185


def test_sam_manual_prompt_comes_from_clicked_rectangle(monkeypatch):
    path=FakePath(still_right=True)
    x0,y0,x1,y1=(149/220,30/120,179/220,105/120)
    target=TargetPath(path,np.arange(12)/12,25,(x0+x1)/2,(y0+y1)/2,.5,x0,y0,x1,y1)
    # A stationary target should still produce a box prompt for SAM.
    from timeweave import video
    monkeypatch.setattr(video,'camera_step',lambda *args,**kw: np.eye(3))
    prompt=sam_seed(path,np.arange(12)/12,25,None,.5,path.frames[6],target)
    assert prompt is not None and prompt[62,159] == 255
    assert prompt[62,33] == 0


def test_preview_api_renders_selected_region(tmp_path):
    path=tmp_path/'people.mp4'
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),12,(220,120))
    assert writer.isOpened()
    for i in range(12):
        writer.write(scene(i)[0])
    writer.release()
    box=dict(target_x=str(171/220),target_y=str(65/120),target_time='.5',
             target_box_x0=str(152/220),target_box_y0=str(27/120),
             target_box_x1=str(190/220),target_box_y1=str(103/120))
    client=TestClient(app)
    bad=client.post('/api/target-preview',files={'file':('people.mp4',path.read_bytes(),'video/mp4')},
                    data={k:v for k,v in box.items() if k!='target_box_x1'})
    assert bad.status_code == 422
    response=client.post('/api/target-preview',files={'file':('people.mp4',path.read_bytes(),'video/mp4')},
                         data={**box,'threshold':'25'})
    assert response.status_code == 200,response.text[:200]
    assert response.headers['content-type']=='image/png'
    image=cv2.imdecode(np.frombuffer(response.content,np.uint8),cv2.IMREAD_COLOR)
    assert image.shape[:2]==(120,220)


def test_html_has_visible_box_picker_controls():
    html=TestClient(app).get('/').text
    for item in ('subjectCanvas','drawSubject','verifySubject','subjectMaskPreview'):
        assert f'id="{item}"' in html
    js=TestClient(app).get('/web/video.js').text
    assert "target_box_x0" in js
    assert 'setPointerCapture' in js


def test_browser_independent_frame_picker(tmp_path):
    path=tmp_path/'persons.mov'
    # OpenCV decodes this MJPEG/MOV-style input as a browser-independent fallback.
    # Use MP4 bytes here: endpoint should return ordinary JPEG data URLs.
    mp4=tmp_path/'persons.mp4'
    writer=cv2.VideoWriter(str(mp4),cv2.VideoWriter_fourcc(*'mp4v'),12,(220,120))
    for i in range(12):
        writer.write(scene(i)[0])
    writer.release()
    response=TestClient(app).post('/api/target-frames',
       files={'file':('persons.mp4',mp4.read_bytes(),'video/mp4')})
    assert response.status_code==200,response.text[:180]
    frames=response.json()['frames']
    assert len(frames)>=8
    assert frames[0]['image'].startswith('data:image/jpeg;base64,')
    assert frames[-1]['time']>frames[0]['time']


def test_selected_box_reaches_both_renderers(monkeypatch):
    import server
    passed=[]
    def render_both(source, folder, count, threshold, people_only, extraction_model, target_point=None):
        passed.append(target_point)
        return {'outputs': {'activation': {'video':'activation.mp4'},
                            'superspeed': {'video':'superspeed.mp4'}}}
    monkeypatch.setattr(server,'process_dual_trail_video',render_both)
    chosen={'target_x':'0.75','target_y':'0.5','target_time':'0.8',
            'target_box_x0':'0.70','target_box_y0':'0.3',
            'target_box_x1':'0.80','target_box_y1':'0.75'}
    response=TestClient(app).post('/api/demo',data={'output_mode':'both',**chosen})
    assert response.status_code==200,response.text
    assert len(passed)==1 and passed[0]==(.75,.5,.8,.7,.3,.8,.75)
    TestClient(app).delete('/api/results/'+response.json()['job_id'])
