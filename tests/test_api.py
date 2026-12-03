import asyncio
from pathlib import Path
import httpx
from server import app

ROOT=Path(__file__).resolve().parents[1]

def request(method,url,**kw):
    async def inner():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            return await client.request(method,url,**kw)
    return asyncio.run(inner())

def test_home_and_health():
    r=request('GET','/')
    assert r.status_code==200 and b'Generate both videos' in r.content
    assert request('GET','/api/health').json()['ok'] is True

def test_process_upload_and_delete():
    payload=(ROOT/'assets'/'demo_runner.mp4').read_bytes()
    r=request('POST','/api/process',data={'moments':'4','style':'balanced'},files={'file':('demo_runner.mp4',payload,'video/mp4')})
    assert r.status_code==200, r.text
    d=r.json()
    assert len(d['methods']['optimized']['moments'])==4
    assert len(d['job_id'])==12
    assert request('GET','/results/'+d['job_id']+'/optimized.png').status_code==200
    assert request('DELETE','/api/results/'+d['job_id']).json()['deleted'] is True

def test_rejects_unsupported_type():
    r=request('POST','/api/process',data={'moments':'5','style':'balanced'},files={'file':('bogus.txt',b'hello','text/plain')})
    assert r.status_code==400

def test_demo_api():
    r=request('POST','/api/demo',data={'moments':'3','style':'clean'})
    assert r.status_code==200,r.text
    d=r.json()
    assert d['demo'] is True
    assert len(d['methods']['uniform']['moments'])==3
    assert request('DELETE','/api/results/'+d['job_id']).json()['deleted'] is True
