"""Optional four-frame diagnostic for testing explicit two-timeline composition.

Runs on arrays ALREADY returned by the project's SAM pass. No extra model.
Does not modify the activation video or its masks. No ghosts, grade, or flow
interpolation: this test isolates the layer architecture alone.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import cv2
import numpy as np
from .explicit_layers import render_two_timeline_frame,build_background


def _caption(img,text):
    h,w=img.shape[:2]
    layer=img.copy()
    cv2.rectangle(layer,(0,0),(w,25),(12,17,19),-1)
    cv2.putText(layer,text[:64],(7,17),cv2.FONT_HERSHEY_SIMPLEX,.44,(235,243,245),1,cv2.LINE_AA)
    return layer


def _read_frame(path,index):
    cap=cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES,index)
        ok,im=cap.read()
        return im if ok else None
    finally:
        cap.release()


def export_explicit_layer_diagnostic(frames,actor_masks,opponent_masks,output_dir,
                                     *,fps,start,end,world_speed=.1,
                                     comparison_mp4=None,times=None,max_donors=32,
                                     actor_speed=1.,timeline=None):
    if opponent_masks is None:
        raise ValueError('Select an opponent to test independent two-person layers.')
    if len(frames)!=len(actor_masks) or len(frames)!=len(opponent_masks):
        raise ValueError('Masks do not match video frames')
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    # No donors before SAM selection, or frames where an expected person is
    # untracked. Missing mask does not prove a clean scene.
    eligible=[j for j in range(len(frames)) if np.any(actor_masks[j]) and np.any(opponent_masks[j])]
    if len(eligible)<3:
        raise ValueError('Too few valid two-person SAM observations for diagnostic')
    requested=times or os.getenv('TIMEWEAVE_LAYER_TEST_TIMES','').strip()
    count = len(timeline) if timeline is not None else len(frames)
    if requested:
        requested_indices=[round(float(x.strip())*fps) for x in requested.split(',') if x.strip()]
        indices=sorted(set(i for i in requested_indices if 0<=i<count))
    else:
        begin=max(0,min(count-1,int(start*fps)))
        stop=max(begin,min(count-1,int(end*fps)))
        indices=sorted(set(np.linspace(begin,stop,5).round().astype(int)[1:]))
    rows=[];results=[];h,w=frames[0].shape[:2]
    for output_frame in indices[:8]:
        t=output_frame/fps
        if timeline is None:
            i=output_frame
            j=min(len(frames)-1, max(0,round((t if t <= start else start+(t-start)*world_speed)*fps)))
        else:
            i=timeline[output_frame]['actor_frame']
            j=timeline[output_frame]['world_frame']
        try:
            background=build_background(frames,actor_masks,opponent_masks,i,
                               max_donors=max_donors,donor_indices=eligible)
            r=render_two_timeline_frame(frames,actor_masks,opponent_masks,i,j,
                        background=background,donor_indices=eligible)
            old=_read_frame(comparison_mp4,output_frame) if comparison_mp4 else None
            if old is None: old=frames[i]
            if old.shape[:2]!=(h,w):old=cv2.resize(old,(w,h))
            overlay=r['image'].copy()
            if r['unknown_pixels']:
                unknown=r['unknown_exposed'];overlay[unknown]=(210,60,215)
            known=np.uint8(background.known)*255
            plate=background.image.copy()
            plate[~(background.known|background.estimated)]=(210,60,215)
            panels=[_caption(old,'Current two timelines (graded)'),
                    _caption(plate,'Empty-scene plate | purple=unknown'),
                    _caption(r['image'],f'Explicit layers | {actor_speed:g}x actor / {world_speed:g}x opponent'),
                    _caption(overlay,'Missing background shown purple')]
            row=np.hstack(panels)
            cv2.putText(row, f'{t:.2f}s | world {j/fps:.2f}s', (5,h-9),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,255,255),1)
            rows.append(row)
            results.append({'fast_time':round(t,4),'world_time':round(j/fps,4),
                            'background_observed_fraction_in_holes':round(float(background.confidence),3),
                            'background_inpainted_pixels':int(background.estimated.sum()),
                            'unseen_background_exposed_pixels':r['unknown_pixels'],
                            'status':'needs_more_background' if r['unknown_pixels'] else 'layers_generated',
                            'note':'Visible SAM pixels only; hidden body was NOT reconstructed.'})
        except (ValueError,cv2.error) as e:
            error=np.zeros((h,w*4,3),np.uint8)
            cv2.putText(error,f'{t:.2f}s: {str(e)[:95]}',(10,55),cv2.FONT_HERSHEY_SIMPLEX,.52,(0,200,255),1)
            rows.append(error)
            results.append({'fast_time':round(t,4),'status':'rejected','reason':str(e)})
    if not rows:
        raise ValueError('No suitable timeline frames for diagnostic')
    png=output_dir/'explicit_layer_comparison.png'
    ok=cv2.imwrite(str(png),np.vstack(rows))
    if not ok:raise ValueError('Unable to write layer diagnostic')
    report={'experimental':True,'SAM_masks_used':True,
            'no_ghosts':True,'no_color_grade':True,'world_interpolation':'nearest',
            'frames':results,'comparison_image':png.name}
    report_path=output_dir/'explicit_layer_report.json'
    report_path.write_text(json.dumps(report,indent=2))
    return report
