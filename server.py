"""FastAPI app for local-first Motion Story processing.

No data is transmitted to a remote service. The user's video is stored locally in
outputs/<jobid>/source.<ext>; delete the directory to remove it.
"""
from __future__ import annotations
from pathlib import Path
import shutil
import uuid
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from timeweave.core import process_video
from timeweave.sam import SAM_RESOLUTIONS
from timeweave.video import process_trail_video, process_dual_trail_video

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

async def render_job(src, jobdir, moments, style, threshold, output_mode, people_only, extraction_model):
    if output_mode == 'both':
        return await run_in_threadpool(
            process_dual_trail_video, src, jobdir, moments, threshold, people_only, extraction_model,
        )
    if output_mode in {'video', 'activation'}:
        return await run_in_threadpool(
            process_trail_video, src, jobdir, moments, threshold,
            output_mode == 'activation', people_only, extraction_model,
        )
    return await run_in_threadpool(process_video, src, jobdir, moments, style, threshold)


def validate_extraction_model(output_mode, extraction_model):
    if extraction_model != 'default' and extraction_model not in SAM_RESOLUTIONS:
        raise HTTPException(400, 'Unknown subject extraction model')
    if extraction_model in SAM_RESOLUTIONS and output_mode == 'photo':
        raise HTTPException(400, 'SAM extraction requires a motion trail video')


@app.post('/api/process')
async def process(file: UploadFile=File(...),moments:int=Form(5),style:str=Form('balanced'),threshold:float=Form(25),output_mode:str=Form('photo'),people_only:bool=Form(False),extraction_model:str=Form('default')):
    if output_mode not in {'photo','video','activation','both'}:
        raise HTTPException(400,'Unknown output mode')
    validate_extraction_model(output_mode, extraction_model)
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
        result=await render_job(src,jobdir,moments,style,threshold,output_mode,people_only,extraction_model)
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
async def demo(moments:int=Form(5),style:str=Form('balanced'),threshold:float=Form(25),output_mode:str=Form('photo'),people_only:bool=Form(False),extraction_model:str=Form('default')):
    if output_mode not in {'photo','video','activation','both'} or moments<2 or moments>(10 if output_mode=='photo' else 16) or style not in {'clean','balanced','dynamic'} or not 8<=threshold<=100:
        raise HTTPException(400,'Invalid demo settings')
    validate_extraction_model(output_mode, extraction_model)
    job=uuid.uuid4().hex[:12]
    jobdir=OUTPUT/job
    jobdir.mkdir(parents=True,exist_ok=True)
    try:
        result=await render_job(ROOT/'assets'/'demo_runner.mp4',jobdir,moments,style,threshold,output_mode,people_only,extraction_model)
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
