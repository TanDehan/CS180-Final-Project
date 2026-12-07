"""FastAPI app for local-first Motion Story processing.

No data is transmitted to a remote service. The user's video is stored locally in
outputs/<jobid>/source.<ext>; delete the directory to remove it.
"""
from __future__ import annotations
from pathlib import Path
import shutil
import uuid
import json
import logging
import subprocess
from tempfile import NamedTemporaryFile
import cv2
import numpy as np
import imageio_ffmpeg
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.encoders import jsonable_encoder
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from timeweave.core import process_video
from timeweave.sam import SAM_RESOLUTIONS
from timeweave.video import process_trail_video, process_dual_trail_video
from timeweave.independent import (
    MAX_AFTERIMAGES, process_selected_activation, validate_prompt, validate_speeds, prompt_at,
)
from timeweave.highlight import suggest_highlight
from timeweave.autotune import analyze_speeds
from timeweave.exports import export_segments

logger = logging.getLogger(__name__)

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
    return {'ok':True,'name':'Time Weaving','version':'1.0.1',
            'capabilities':{'subject_preview':True,'selected_actor':True}}

async def render_job(src, jobdir, moments, style, threshold, output_mode, people_only, extraction_model, ending_mode="anime", camera_mode="original", ghost_style="anime_bold", grade_style="cinematic"):
    if output_mode == 'both':
        return await run_in_threadpool(
            process_dual_trail_video, src, jobdir, moments, threshold, people_only, extraction_model, ending_mode,
            camera_mode, ghost_style, grade_style,
        )
    if output_mode in {'video', 'activation'}:
        return await run_in_threadpool(
            process_trail_video, src, jobdir, moments, threshold,
            output_mode == 'activation', people_only, extraction_model, ending_mode=ending_mode,
            camera_mode=camera_mode, ghost_style=ghost_style, grade_style=grade_style,
        )
    return await run_in_threadpool(process_video, src, jobdir, moments, style, threshold)


def safe_json_result(result):
    """Convert renderer metadata to JSON primitives before FastAPI serializes it.

    The response can contain NumPy scalar counts, notably on Windows where
    np.int32 is common. Encoding here also means any encoding error remains
    inside the route's error-handling block rather than failing afterward.
    """
    return jsonable_encoder(result, custom_encoder={
        np.generic: lambda value: value.item(),
        np.ndarray: lambda value: value.tolist(),
    })


def validate_activation_look(camera_mode, ghost_style, grade_style):
    if camera_mode not in {'original', 'follow'}:
        raise HTTPException(400, 'Unknown camera mode')
    if ghost_style not in {'anime_bold', 'soft'}:
        raise HTTPException(400, 'Unknown ghost style')
    if grade_style not in {'cinematic', 'classic'}:
        raise HTTPException(400, 'Unknown grade style')


def validate_extraction_model(output_mode, extraction_model):
    if extraction_model != 'default' and extraction_model not in SAM_RESOLUTIONS:
        raise HTTPException(400, 'Unknown subject extraction model')
    if extraction_model in SAM_RESOLUTIONS and output_mode == 'photo':
        raise HTTPException(400, 'SAM extraction requires a motion trail video')


def decode_selection(subject_points: str, selection_time: float):
    try:
        parsed = json.loads(subject_points)
    except (ValueError, TypeError) as exc:
        raise HTTPException(400, 'Invalid subject selection.') from exc
    try:
        return validate_prompt(parsed, selection_time)
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc


def quick_clip(source, destination, *, start=None, end=None, quick=True):
    """Actually reduce frames decoded by SAM, not just downscale the final MP4."""
    if start is not None and start < 0:
        raise ValueError('Clip start must not be negative.')
    if end is not None and (start is None or end <= start):
        raise ValueError('Clip end must be after its start.')
    command=[imageio_ffmpeg.get_ffmpeg_exe(), '-loglevel', 'error', '-y']
    if start is not None:
        command += ['-ss', str(start)]
    command += ['-i', str(source)]
    if end is not None:
        command += ['-t', str(end-start)]
    if quick:
        command += ['-vf', r'scale=w=if(gte(iw\,ih)\,min(360\,iw)\,-2):h=if(gte(iw\,ih)\,-2\,min(360\,ih)),fps=12']
    command += ['-c:v','libx264','-preset','ultrafast','-crf','22','-c:a','aac',str(destination)]
    subprocess.run(command, check=True, capture_output=True)
    return destination


@app.post('/api/subject-preview')
async def subject_preview(file: UploadFile=File(None), subject_points: str=Form('[]'),
                          selection_time: float=Form(0), extraction_model: str=Form('sam_fast'),
                          use_demo: bool=Form(False)):
    """Render a *real* SAM mask preview for user-selected positive/negative clicks."""
    if extraction_model not in SAM_RESOLUTIONS:
        raise HTTPException(400,'Mask preview requires SAM 2.1 Tiny.')
    points=decode_selection(subject_points, selection_time)
    from timeweave.sam import SamTracker
    suffix=Path(file.filename or '').suffix.lower() if file else '.mp4'
    if not use_demo and (file is None or suffix not in {'.mp4','.mov','.avi','.mkv','.webm','.m4v'}):
        raise HTTPException(400,'Choose a supported video first.')
    temp=None
    try:
        if use_demo:
            source=ROOT/'assets'/'demo_runner.mp4'
        else:
            temp=NamedTemporaryFile(suffix=suffix, delete=False)
            with temp:
                size=0
                while data:=await file.read(1024*1024):
                    size+=len(data)
                    if size>120*1024*1024:
                        raise ValueError('Video is too large.')
                    temp.write(data)
            source=Path(temp.name)
        cap=cv2.VideoCapture(str(source))
        try:
            cap.set(cv2.CAP_PROP_POS_MSEC, selection_time*1000)
            ok,frame=cap.read()
        finally:
            cap.release()
        if not ok:
            raise ValueError('Unable to read the selected video frame.')
        h,w=frame.shape[:2]
        scale=min(1,360/max(w,h))
        frame=cv2.resize(frame,(max(2,round(w*scale/2)*2),max(2,round(h*scale/2)*2)))
        tracker=SamTracker(SAM_RESOLUTIONS[extraction_model])
        protect_other=any(p['label']==0 for p in points)
        tracked=tracker._track_window([(selection_time,frame)],
             lambda t,img: prompt_at(points,t,img), None,
             protect_others=True)[0] if protect_other else tracker._track_window(
             [(selection_time,frame)],lambda t,img: prompt_at(points,t,img),None)[0]
        mask,other_mask=tracked if protect_other else (tracked,None)
        if mask is None or not mask.any():
            raise ValueError('SAM could not segment your selected subject. Try another frame or add clicks.')
        if protect_other and (other_mask is None or not np.any(other_mask)):
            raise ValueError("Could not identify the secondary subject. Try another red point.")
        overlay=frame.copy()
        tint=np.zeros_like(frame)
        tint[:]=(255,200,30)
        alpha=np.float32(mask)/255*.40
        overlay=np.uint8(frame*(1-alpha[:,:,None])+tint*alpha[:,:,None])
        outline=cv2.morphologyEx(mask,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))
        overlay[outline>0]=(0,250,255)
        if other_mask is not None and np.any(other_mask):
            # Also preview the opponent protection, otherwise users cannot
            # tell whether their red point will actually protect the fist.
            red=np.zeros_like(frame)
            red[:]=(35,35,245)
            weight=other_mask.astype(np.float32)/255*.30
            overlay=np.uint8(overlay*(1-weight[:,:,None])+red*weight[:,:,None])
            outline_other=cv2.morphologyEx(other_mask,cv2.MORPH_GRADIENT,
                                           np.ones((3,3),np.uint8))
            overlay[outline_other>0]=(45,55,255)
            overlay[outline>0]=(0,250,255)
        ok,png=cv2.imencode('.png',overlay)
        if not ok:
            raise ValueError('Could not encode selection preview.')
        return Response(content=png.tobytes(), media_type='image/png',
                        headers={'X-Subject-Coverage':str(round(float((mask>0).mean()),4)),
                                 'X-Opponent-Coverage':str(round(float((other_mask>0).mean()),4))
                                                       if other_mask is not None else '0'})
    except ValueError as exc:
        raise HTTPException(422,str(exc))
    finally:
        if file:
            await file.close()
        if temp is not None:
            Path(temp.name).unlink(missing_ok=True)

@app.post('/api/auto-tune')
async def auto_tune(file: UploadFile=File(...), subject_points:str=Form('[]'), selection_time:float=Form(0),
                    clip_mode:str=Form('full'), clip_start:float|None=Form(None), clip_end:float|None=Form(None),
                    quick_preview:bool=Form(False)):
    try:
        points=decode_selection(subject_points,selection_time)
        if clip_mode not in {'full','highlight'}: raise ValueError('Unknown clip length option.')
        if (clip_start is None)!=(clip_end is None) or (clip_start is not None and
                (not np.isfinite([clip_start,clip_end]).all() or clip_start<0 or clip_end<=clip_start or clip_end-clip_start>25)):
            raise ValueError('Choose a valid clip range of up to 25 seconds.')
        suffix=Path(file.filename or '').suffix.lower()
        if suffix not in {'.mp4','.mov','.avi','.mkv','.webm','.m4v'}: raise ValueError('Unsupported video format.')
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            src=Path(folder)/('source'+suffix)
            total=0
            with src.open('wb') as dest:
                while chunk:=await file.read(1024*1024):
                    total+=len(chunk)
                    if total>120*1024*1024: raise ValueError('Maximum upload size is 120 MB.')
                    dest.write(chunk)
            if clip_mode=='highlight' and clip_start is None:
                clip_start,clip_end=await run_in_threadpool(suggest_highlight,src,around=selection_time)
            if clip_start is not None:
                if not clip_start<=selection_time<clip_end: raise ValueError('Select a frame within the clip range.')
                chosen=Path(folder)/'clip.mp4'
                await run_in_threadpool(quick_clip,src,chosen,start=clip_start,end=clip_end,quick=quick_preview)
            else: chosen=src
            result=await run_in_threadpool(analyze_speeds,chosen,points,selection_time-(clip_start or 0.),quick=quick_preview)
            if clip_mode=='highlight':
                result['warning']=' '.join(x for x in (result['warning'],'Highlight endpoint may change after SAM tracking; timing is an estimate.') if x)
            return safe_json_result(result)
    except ValueError as exc: raise HTTPException(422,str(exc)) from exc
    except HTTPException: raise
    except Exception as exc:
        logger.exception('Speed analysis failed')
        raise HTTPException(500,'Could not analyze speeds. Manual controls remain available.') from exc
    finally: await file.close()

@app.post('/api/process')
async def process(file: UploadFile=File(...),moments:int=Form(5),style:str=Form('balanced'),threshold:float=Form(25),output_mode:str=Form('photo'),people_only:bool=Form(False),extraction_model:str=Form('default'),ending_mode:str=Form('anime'),camera_mode:str=Form('original'),ghost_style:str=Form('anime_bold'),grade_style:str=Form('cinematic'),subject_points:str=Form('[]'),selection_time:float=Form(0),world_mode:str=Form('standard'),world_speed:float=Form(.1),quick_preview:bool=Form(False),clip_mode:str=Form('full'),world_interpolation:str=Form('flow'),clip_start:float|None=Form(None),clip_end:float|None=Form(None),actor_speed:float=Form(1.0),trim_quiet_outro:bool=Form(False),superspeed:float=Form(3.0),superspeed_strategy:str=Form('full'),export_mode:str=Form('combined')):
    if export_mode not in {'combined','ghost','speed','both'} or (export_mode != 'combined' and (world_mode!='independent' or ending_mode!='converge')):
        raise HTTPException(400,'Separate exports require independent Snap-back mode.')
    if output_mode not in {'photo','video','activation','both'}:
        raise HTTPException(400,'Unknown output mode')
    if superspeed_strategy not in {'full','primary'}:
        raise HTTPException(400,'Unknown superspeed strategy')
    if world_mode not in {'standard', 'independent'}:
        raise HTTPException(400,'Unknown world timing mode')
    if clip_mode not in {'highlight','full'}:
        raise HTTPException(400,'Unknown clip length option')
    if world_interpolation not in {'flow','nearest'}:
        raise HTTPException(400,'Unknown world interpolation mode')
    try:
        validate_speeds(actor_speed, world_speed, superspeed)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if (clip_start is None) != (clip_end is None) or (clip_start is not None and
            (clip_start < 0 or clip_end <= clip_start or clip_end-clip_start > 25)):
        raise HTTPException(400,'Choose a valid clip range of up to 25 seconds.')
    if world_mode == 'independent':
        if output_mode != 'activation' or extraction_model not in SAM_RESOLUTIONS:
            raise HTTPException(400,'Independent world requires Activation-only and SAM.')
        points=decode_selection(subject_points,selection_time)
    else:
        points=None
        if subject_points not in ('[]',''):
            raise HTTPException(400,'Selected subject requires Independent World mode.')
    validate_extraction_model(output_mode, extraction_model)
    validate_activation_look(camera_mode, ghost_style, grade_style)
    if ending_mode not in {'anime', 'converge'}:
        raise HTTPException(400, 'Unknown ghost ending mode')
    if moments<2 or moments>(10 if output_mode=='photo' else MAX_AFTERIMAGES):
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
        chosen=src
        offset=0.
        auto_highlight=False
        if clip_mode == 'highlight' and clip_start is None:
            clip_start,clip_end=suggest_highlight(src,around=selection_time if points else None)
            auto_highlight=True
        if quick_preview or clip_start is not None:
            chosen=jobdir/'preview_source.mp4'
            quick_clip(src,chosen,start=clip_start,end=clip_end,quick=quick_preview)
            offset=clip_start or 0.
        if world_mode == 'independent':
            result=await run_in_threadpool(
                process_selected_activation,chosen,jobdir,points=points,
                seed_time=max(0.,selection_time-offset),count=moments,
                extraction_model=extraction_model, quick_preview=quick_preview,
                world_speed=world_speed,actor_speed=actor_speed,ending_mode=ending_mode,camera_mode=camera_mode,
                ghost_style=ghost_style,grade_style=grade_style,clip_mode=clip_mode,
                world_interpolation=world_interpolation,trim_quiet_outro=trim_quiet_outro,superspeed=superspeed,superspeed_strategy=superspeed_strategy)
        else:
            result=await render_job(chosen,jobdir,moments,style,threshold,output_mode,people_only,
                                    extraction_model,ending_mode,camera_mode,ghost_style,grade_style)
        if export_mode != 'combined':
            result['exports']=await run_in_threadpool(export_segments,jobdir,result,export_mode)
        result['export_mode']=export_mode
        result['quick_preview']=quick_preview
        result['clip_mode']=clip_mode
        result['auto_highlight']=auto_highlight
        result['source_clip_range']=[clip_start,clip_end] if clip_start is not None else None
        result['job_id']=job
        return safe_json_result(result)
    except ValueError as exc:
        shutil.rmtree(jobdir,ignore_errors=True)
        raise HTTPException(422,str(exc))
    except Exception:
        logger.exception('Video processing failed for job %s', job)
        shutil.rmtree(jobdir,ignore_errors=True)
        raise HTTPException(500,'Video processing failed. Try an H.264 MP4 with a stationary camera.')
    finally:
        await file.close()

@app.post('/api/demo')
async def demo(moments:int=Form(5),style:str=Form('balanced'),threshold:float=Form(25),output_mode:str=Form('photo'),people_only:bool=Form(False),extraction_model:str=Form('default'),ending_mode:str=Form('anime'),camera_mode:str=Form('original'),ghost_style:str=Form('anime_bold'),grade_style:str=Form('cinematic')):
    if output_mode not in {'photo','video','activation','both'} or moments<2 or moments>(10 if output_mode=='photo' else MAX_AFTERIMAGES) or style not in {'clean','balanced','dynamic'} or not 8<=threshold<=100:
        raise HTTPException(400,'Invalid demo settings')
    validate_extraction_model(output_mode, extraction_model)
    validate_activation_look(camera_mode, ghost_style, grade_style)
    if ending_mode not in {'anime', 'converge'}:
        raise HTTPException(400, 'Unknown ghost ending mode')
    job=uuid.uuid4().hex[:12]
    jobdir=OUTPUT/job
    jobdir.mkdir(parents=True,exist_ok=True)
    try:
        result=await render_job(ROOT/'assets'/'demo_runner.mp4',jobdir,moments,style,threshold,output_mode,people_only,extraction_model,ending_mode,camera_mode,ghost_style,grade_style)
        result['job_id']=job
        result['demo']=True
        return safe_json_result(result)
    except ValueError as exc:
        shutil.rmtree(jobdir,ignore_errors=True)
        raise HTTPException(422,str(exc))

    except Exception:
        logger.exception('Demo rendering failed for job %s', job)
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
