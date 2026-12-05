"""FastAPI app for local-first Motion Story processing.

No data is transmitted to a remote service. The user's video is stored locally in
outputs/<jobid>/source.<ext>; delete the directory to remove it.
"""
from __future__ import annotations
from pathlib import Path
import shutil
import uuid
import base64
from tempfile import TemporaryDirectory
import cv2
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from timeweave.core import process_video
from timeweave.sam import SAM_RESOLUTIONS
from timeweave.video import process_trail_video, process_dual_trail_video
from timeweave.core import load_frames
from timeweave.motion import CameraPath, subject_mask
from timeweave.target import TargetPath

ROOT=Path(__file__).resolve().parent
OUTPUT=ROOT/'outputs'
OUTPUT.mkdir(exist_ok=True)
WEB=ROOT/'web'
app=FastAPI(title='Time Weaving — Motion Story',version='1.0.0')
app.mount('/web',StaticFiles(directory=WEB),name='web')
app.mount('/results',StaticFiles(directory=OUTPUT),name='results')
app.mount('/assets',StaticFiles(directory=ROOT/'assets'),name='assets')

@app.get('/')
async def index():
    return FileResponse(WEB/'video.html')

@app.get('/api/health')
async def health():
    return {'ok':True,'name':'Time Weaving','version':'1.0.0'}

async def render_job(src, jobdir, moments, style, threshold, output_mode, people_only, extraction_model, target_point=None):
    if output_mode == 'both':
        return await run_in_threadpool(
            process_dual_trail_video, src, jobdir, moments, threshold, people_only, extraction_model,
            *([target_point] if target_point is not None else []),
        )
    if output_mode in {'video', 'activation'}:
        return await run_in_threadpool(
            process_trail_video, src, jobdir, moments, threshold,
            output_mode == 'activation', people_only, extraction_model,
            **({'target_point': target_point} if target_point is not None else {}),
        )
    return await run_in_threadpool(process_video, src, jobdir, moments, style, threshold)


def validate_extraction_model(output_mode, extraction_model):
    if extraction_model != 'default' and extraction_model not in SAM_RESOLUTIONS:
        raise HTTPException(400, 'Unknown subject extraction model')
    if extraction_model in SAM_RESOLUTIONS and output_mode == 'photo':
        raise HTTPException(400, 'SAM extraction requires a motion trail video')



def validate_target(output_mode, target_x, target_y, target_time,
                    box_x0=None, box_y0=None, box_x1=None, box_y1=None):
    provided = [v is not None for v in (target_x, target_y, target_time)]
    has_box = [v is not None for v in (box_x0, box_y0, box_x1, box_y1)]
    if any(provided) and not all(provided):
        raise HTTPException(400, 'Subject selection needs x, y and timestamp together')
    if any(has_box) and not all(has_box):
        raise HTTPException(400, 'Subject selection requires all four box coordinates')
    if any(has_box) and not all(provided):
        raise HTTPException(400, 'A subject box also needs a center and timestamp')
    if not any(provided):
        return None
    if output_mode == 'photo':
        raise HTTPException(400, 'Subject picking is available for trail videos')
    if not (0 <= target_x <= 1 and 0 <= target_y <= 1 and 0 <= target_time <= 25):
        raise HTTPException(400, 'Selected subject must be inside the first 25 seconds of the video')
    if all(has_box):
        if not (0 <= box_x0 < target_x < box_x1 <= 1 and
                0 <= box_y0 < target_y < box_y1 <= 1):
            raise HTTPException(400, 'The target box must contain the selected subject')
        if box_x1 - box_x0 < .015 or box_y1 - box_y0 < .015:
            raise HTTPException(400, 'Draw a larger box around the intended subject')
        return (target_x, target_y, target_time, box_x0, box_y0, box_x1, box_y1)
    return (target_x, target_y, target_time)


def _render_target_preview(source, target_point, threshold):
    frames, times, _ = load_frames(source, max_frames=60)
    path = CameraPath(frames)
    target = TargetPath(path, times, threshold, *target_point)
    index = target.anchor_index
    original = frames[index]
    box = target.box_for_anchor(index)
    bg, valid = path.background(index)
    mask, _ = subject_mask(original,bg,valid,threshold,
                           select_center=target.center_for_anchor(index),
                           select_box=box,strict=True)
    canvas = original.copy().astype(np.float32)
    selected = mask > 0
    if selected.any():
        canvas[selected] = 0.45 * canvas[selected] + 0.55 * np.array([120,240,75],np.float32)
    if box is not None:
        x0,y0,x1,y1=np.round(box).astype(int)
        cv2.rectangle(canvas,(x0,y0),(x1,y1),(0,235,255) if not selected.any() else (90,255,170),2)
    ok, image = cv2.imencode('.png', np.uint8(np.clip(canvas,0,255)))
    if not ok:
        raise ValueError('Could not create a subject selection preview.')
    return Response(bytes(image),media_type='image/png',headers={
        'X-Target-Detected':'yes' if selected.any() else 'no',
        'Cache-Control':'no-store',
    })


def _extract_picker_frames(source):
    """Decode video frames with OpenCV, including MOV files unsupported by HTML5."""
    frames,times,_=load_frames(source,max_frames=20)
    choices=[]
    for frame,t in zip(frames,times):
        ok,payload=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,78])
        if not ok:
            raise ValueError('Could not decode preview frames from this video.')
        choices.append({'time':round(float(t),5),
                        'image':'data:image/jpeg;base64,' + base64.b64encode(payload).decode('ascii')})
    return {'frames':choices}


@app.post('/api/target-frames')
async def target_frames(file:UploadFile=File(...)):
    suffix=Path(file.filename or '').suffix.lower()
    if suffix not in {'.mp4','.mov','.avi','.mkv','.webm','.m4v'}:
        raise HTTPException(400,'Select an accepted video format.')
    try:
        with TemporaryDirectory() as tmp:
            source=Path(tmp)/('source'+suffix)
            total=0
            with source.open('wb') as stream:
                while chunk:=await file.read(1024*1024):
                    total+=len(chunk)
                    if total>120*1024*1024:
                        raise HTTPException(413,'Maximum upload size is 120 MB.')
                    stream.write(chunk)
            return await run_in_threadpool(_extract_picker_frames,source)
    except ValueError as exc:
        raise HTTPException(422,str(exc))
    finally:
        await file.close()


@app.post('/api/demo-target-frames')
async def demo_target_frames():
    return await run_in_threadpool(_extract_picker_frames,ROOT/'assets'/'demo_runner.mp4')


@app.post('/api/target-preview')
async def target_preview(file: UploadFile=File(...), threshold:float=Form(25),
                         target_x:float=Form(...),target_y:float=Form(...),target_time:float=Form(...),
                         target_box_x0:float=Form(...),target_box_y0:float=Form(...),
                         target_box_x1:float=Form(...),target_box_y1:float=Form(...)):
    target = validate_target('both',target_x,target_y,target_time,
                             target_box_x0,target_box_y0,target_box_x1,target_box_y1)
    suffix=Path(file.filename or '').suffix.lower()
    if suffix not in {'.mp4','.mov','.avi','.mkv','.webm','.m4v'}:
        raise HTTPException(400,'Select a video file to preview the target.')
    if not 8 <= threshold <= 100:
        raise HTTPException(400,'Sensitivity must be between 8 and 100')
    try:
        with TemporaryDirectory() as tmp:
            source = Path(tmp)/('source'+suffix)
            total=0
            with source.open('wb') as stream:
                while chunk:=await file.read(1024*1024):
                    total += len(chunk)
                    if total > 120*1024*1024:
                        raise HTTPException(413,'Maximum upload size is 120 MB.')
                    stream.write(chunk)
            return await run_in_threadpool(_render_target_preview, source, target, threshold)
    except ValueError as exc:
        raise HTTPException(422,str(exc))
    finally:
        await file.close()


@app.post('/api/demo-target-preview')
async def demo_target_preview(threshold:float=Form(25),
                              target_x:float=Form(...),target_y:float=Form(...),target_time:float=Form(...),
                              target_box_x0:float=Form(...),target_box_y0:float=Form(...),
                              target_box_x1:float=Form(...),target_box_y1:float=Form(...)):
    target=validate_target('both',target_x,target_y,target_time,
                           target_box_x0,target_box_y0,target_box_x1,target_box_y1)
    return await run_in_threadpool(_render_target_preview, ROOT/'assets'/'demo_runner.mp4',target,threshold)

@app.post('/api/process')
async def process(file: UploadFile=File(...),moments:int=Form(5),style:str=Form('balanced'),threshold:float=Form(25),output_mode:str=Form('photo'),people_only:bool=Form(False),extraction_model:str=Form('default'),target_x:float|None=Form(None),target_y:float|None=Form(None),target_time:float|None=Form(None),target_box_x0:float|None=Form(None),target_box_y0:float|None=Form(None),target_box_x1:float|None=Form(None),target_box_y1:float|None=Form(None)):
    if output_mode not in {'photo','video','activation','both'}:
        raise HTTPException(400,'Unknown output mode')
    validate_extraction_model(output_mode, extraction_model)
    target_point = validate_target(output_mode, target_x, target_y, target_time, target_box_x0, target_box_y0, target_box_x1, target_box_y1)
    if moments<2 or moments>(10 if output_mode=='photo' else 16):
        raise HTTPException(400,'Count outside the supported range for this mode')
    if style not in {'clean','balanced','dynamic'}:
        raise HTTPException(400,'Unknown composition style')
    if not 8<=threshold<=100:
        raise HTTPException(400,'Sensitivity must be between 8 and 100')
    suffix=Path(file.filename or '').suffix.lower()
    if suffix not in {'.mp4','.mov','.avi','.mkv','.webm','.m4v'}:
        raise HTTPException(400,'Please upload MP4, MOV, AVI, MKV or WEBM video.')
    job=uuid.uuid4().hex[:12]
    jobdir=OUTPUT/job
    jobdir.mkdir(parents=True,exist_ok=True)
    src=jobdir/f'source{suffix}'
    total=0
    try:
        with src.open('wb') as dest:
            while chunk:=await file.read(1024*1024):
                total+=len(chunk)
                if total>120*1024*1024:
                    raise ValueError('Maximum upload size is 120 MB. Shorten or compress the clip.')
                dest.write(chunk)
        if total<100:
            raise ValueError('The uploaded video appears empty.')
        result=await render_job(src,jobdir,moments,style,threshold,output_mode,people_only,extraction_model,
                                *([target_point] if target_point is not None else []))
        result['job_id']=job
        return result
    except ValueError as exc:
        shutil.rmtree(jobdir,ignore_errors=True)
        raise HTTPException(422,str(exc))
    except Exception:
        shutil.rmtree(jobdir,ignore_errors=True)
        raise HTTPException(500,'Video processing failed. Try an H.264 MP4 with a stationary camera.')
    finally:
        await file.close()

@app.post('/api/demo')
async def demo(moments:int=Form(5),style:str=Form('balanced'),threshold:float=Form(25),output_mode:str=Form('photo'),people_only:bool=Form(False),extraction_model:str=Form('default'),target_x:float|None=Form(None),target_y:float|None=Form(None),target_time:float|None=Form(None),target_box_x0:float|None=Form(None),target_box_y0:float|None=Form(None),target_box_x1:float|None=Form(None),target_box_y1:float|None=Form(None)):
    if output_mode not in {'photo','video','activation','both'} or moments<2 or moments>(10 if output_mode=='photo' else 16) or style not in {'clean','balanced','dynamic'} or not 8<=threshold<=100:
        raise HTTPException(400,'Invalid demo settings')
    validate_extraction_model(output_mode, extraction_model)
    target_point = validate_target(output_mode, target_x, target_y, target_time, target_box_x0, target_box_y0, target_box_x1, target_box_y1)
    job=uuid.uuid4().hex[:12]
    jobdir=OUTPUT/job
    jobdir.mkdir(parents=True,exist_ok=True)
    try:
        result=await render_job(ROOT/'assets'/'demo_runner.mp4',jobdir,moments,style,threshold,output_mode,people_only,extraction_model,
                                *([target_point] if target_point is not None else []))
        result['job_id']=job
        result['demo']=True
        return result
    except ValueError as exc:
        shutil.rmtree(jobdir,ignore_errors=True)
        raise HTTPException(422,str(exc))

    except Exception:
        shutil.rmtree(jobdir,ignore_errors=True)
        raise HTTPException(500,'Video processing failed.')

@app.delete('/api/results/{job_id}')
async def delete_job(job_id:str):
    if len(job_id)!=12 or any(c not in '0123456789abcdef' for c in job_id):
        raise HTTPException(400,'Invalid ID')
    folder=OUTPUT/job_id
    if folder.exists():
        shutil.rmtree(folder)
        return {'deleted':True}
    return {'deleted':False}
