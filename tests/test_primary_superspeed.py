from unittest.mock import patch
import cv2
import numpy as np
import pytest
from timeweave import independent as ind
from test_dynamic_superspeed_schedule import synthetic

@pytest.mark.parametrize('secondary,coverage,expected', [(False,1.,True),(True,1.,True),(False,.1,False)])
def test_primary_replay(tmp_path,secondary,coverage,expected):
    frames,masks,bg=synthetic()
    others=None
    if secondary:
        others=[]
        for j,frame in enumerate(frames):
            m=np.zeros_like(masks[j]); cv2.rectangle(m,(4+j,4),(10+j,17),255,-1)
            frame[m>0]=(40,220,20); others.append(m)
    def plate(fr,ma,j,**kw):
        image=fr[j].copy(); image[ma[j]>0]=bg[ma[j]>0]
        return ind.Plate(image,coverage,np.zeros_like(ma[j]))
    with patch.object(ind,'clean_plate',side_effect=plate):
        r=ind.render_selected_from_arrays(frames,masks,tmp_path/'out.mp4',24,start=.25,end=1.4,
            ending_mode='converge',superspeed=3.,superspeed_strategy='primary',
            occluder_masks=others,stages_path=tmp_path/'stages.mp4',world_interpolation='nearest')
    a=r['superspeed_source_indices']; b=r['superspeed_world_source_indices']; sync=round(r['superspeed_sync_source_time']*24)
    t=r['inspection']['frames']; k=round(r['superspeed_recovery_start']*24)
    assert [x['actor_frame'] for x in t[k:k+len(a)]]==a
    assert [x['world_frame'] for x in t[k:k+len(a)]]==b
    assert t[k+len(a)]['world_frame']==t[k+len(a)]['actor_frame']==sync
    assert not any(x['flash_frame'] for x in t[k:k+len(a)])
    if expected:
        assert r['superspeed_mode']=='primary_action_replay', r['superspeed_warning']
        assert b==list(range(sync-len(a),sync))
        assert r['superspeed_world_average_applied']==1.
        assert r['superspeed_average_applied']>1.
        assert not r['superspeed_primary_fallback']
        assert a!=b
        if secondary:
            cap=cv2.VideoCapture(str(tmp_path/'out.mp4')); cap.set(cv2.CAP_PROP_POS_FRAMES,k)
            ok,f=cap.read(); cap.release(); assert ok
            # Green rectangle must follow world-time, not actor-time position.
            x=7+b[0]; assert f[10,x,1]>160 and f[10,x,1]>f[10,x,2]+70
    else:
        assert r['superspeed_mode']=='full_action_replay'
        assert a==b and r['superspeed_primary_fallback']
