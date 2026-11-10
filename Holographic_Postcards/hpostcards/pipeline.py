"""Generate standalone interactive gallery and reproducible benchmark results."""
from pathlib import Path
from dataclasses import asdict
import json, csv, shutil
import numpy as np
import cv2
from .core import (load_scene,write_image,render,pose_stats,optimize_amplitude,
                   trajectory,evaluate_reference)


def process_scene(folder, output, max_width=700, frames=25, hole_budget=.04,
                  edge_budget=.21, fixed_amplitude=1.0, max_amplitude=1.0):
    folder=Path(folder); output=Path(output); output.mkdir(parents=True,exist_ok=True)
    rgb, d, target=load_scene(folder,max_width)
    best,grid=optimize_amplitude(d,max_amplitude,hole_budget,edge_budget,21)
    fixed=pose_stats(d,fixed_amplitude,hole_budget,edge_budget)
    scene_id=folder.name.lower().replace(' ','_')
    scene_out=output/scene_id
    scene_out.mkdir(exist_ok=True)
    write_image(scene_out/'original.jpg',rgb)
    if target is not None: write_image(scene_out/'reference.jpg',target)
    clipped=(d-np.percentile(d,5))/max(np.percentile(d,95)-np.percentile(d,5),1e-6)
    heat=cv2.applyColorMap(np.uint8(255*np.clip(clipped,0,1)),cv2.COLORMAP_TURBO)
    write_image(scene_out/'depth.jpg',cv2.cvtColor(heat,cv2.COLOR_BGR2RGB))
    sequences={}
    for name,amp in [('fixed',fixed_amplitude),('optimized',best.pose)]:
        poses=trajectory(amp,frames)
        seq=[]
        for i,pos in enumerate(poses):
            im,mask=render(rgb,d,float(pos),fill=True)
            fn=f'{name}_{i:03}.jpg'
            write_image(scene_out/fn, im)
            if i==frames//2:
                write_image(scene_out/f'{name}_peak.jpg',im)
                mask_vis=rgb.copy()
                mask_vis[mask.astype(bool)]=[255,70,90]
                write_image(scene_out/f'{name}_holes.jpg',mask_vis)
            seq.append(f'assets/{scene_id}/{fn}')
        sequences[name]=seq
    ref_metrics=None
    if target is not None:
        # The only proper stereo-reference evaluation is the fixed, calibrated pose 1.0.
        # Optimized view generally has a different pose; never compare it to the same right image.
        at_right,holes=render(rgb,d,1.,fill=True)
        ref_metrics=evaluate_reference(at_right,target,holes)
        write_image(scene_out/'right_projection.jpg',at_right)
        write_image(scene_out/'right_absolute_error.jpg',np.uint8(np.clip(
            np.mean(np.abs(at_right.astype(float)-target.astype(float)),axis=2)*4.,0,255))[...,None].repeat(3,axis=2))
    if (folder/'DEPTH_SOURCE.txt').exists(): source_mode='predicted_monocular'
    elif folder.parent.name == 'demo': source_mode='synthetic_oracle'
    elif (folder/'disp0.pfm').exists(): source_mode='middlebury_oracle'
    else: source_mode='provided_disparity'
    info={
        'id':scene_id,'name':folder.name.replace('_',' ').title(),
        'image':'assets/'+scene_id+'/original.jpg',
        'depth':'assets/'+scene_id+'/depth.jpg',
        'reference':'assets/'+scene_id+'/reference.jpg' if target is not None else None,
        'right_projection':'assets/'+scene_id+'/right_projection.jpg' if target is not None else None,
        'sequences':sequences,
        'fixed':asdict(fixed),'optimized':asdict(best),
        'candidates':[asdict(q) for q in grid],
        'reference_metrics_at_pose_one':ref_metrics,
        'evaluation_note':'Photo-quality metrics are evaluated at pose=1 against the captured/reference right view. Optimized poses have a different viewpoint and are NOT directly evaluated against that right view.',
        'source_mode': source_mode,
    }
    return info


def build_gallery(scene_dirs, site, max_width=700, frames=25, hole_budget=.04,
                  edge_budget=.21, fixed_amplitude=1., max_amplitude=1.):
    site=Path(site); assets=site/'assets'; assets.mkdir(parents=True,exist_ok=True)
    data=[]
    for scene in scene_dirs:
        data.append(process_scene(scene,assets,max_width,frames,hole_budget,
                                  edge_budget,fixed_amplitude,max_amplitude))
    payload={'project':'Holographic Postcards','dataset_note':'Scenes marked oracle disparity use a disparity map provided with their source scene. The RGB-only path requires monocular inference.',
             'scenes':data}
    (site/'gallery.json').write_text(json.dumps(payload,indent=2))
    # Export CSV of the full score curve, not just chosen poses.
    with (site/'pose_scores.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['scene','pose','parallax_px','hole_fraction','edge_hole_fraction','score','feasible'])
        writer.writeheader()
        for scene in data:
            for item in scene['candidates']:
                writer.writerow(dict(scene=scene['id'],**item))
    return payload
