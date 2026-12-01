"""Create original synthetic action video (no external downloads)."""
from pathlib import Path
import shutil, subprocess
import math
import numpy as np
import cv2

ROOT=Path(__file__).resolve().parent
W,H=640,360
FPS=24
N=144

def make_background():
    rng=np.random.default_rng(8)
    y=np.arange(H)[:,None,None].astype(np.float32)
    x=np.arange(W)[None,:,None].astype(np.float32)
    base=np.zeros((H,W,3),dtype=np.float32)
    sky_top=np.array([212,162,97],dtype=float) # BGR / dusk gradients
    sky_bottom=np.array([225,204,169],dtype=float)
    for yy in range(0,218):
        a=yy/218
        base[yy,:,:]=sky_top*(1-a)+sky_bottom*a
    # distant mountains
    pts=np.array([[0,228],[0,188],[80,166],[148,201],[260,151],[330,202],[425,160],[530,192],[640,148],[640,230]],np.int32)
    cv2.fillPoly(base,[pts],(136,138,111))
    # distant low-rise city silhouettes
    rng2=np.random.default_rng(47)
    for xx in range(0,W,22):
        hh=int(rng2.integers(12,42))
        col=(134+int(xx%3)*5,138+int(xx%4)*3,142+int(xx%5)*3)
        cv2.rectangle(base,(xx,210-hh),(xx+21,228),col,-1)
    # road, stripe, sidewalk
    cv2.rectangle(base,(0,226),(W,H),(51,71,91),-1)
    cv2.rectangle(base,(0,271),(W,278),(91,117,125),-1)
    cv2.rectangle(base,(0,280),(W,H),(78,89,108),-1)
    for xx in range(10,W,104):
        cv2.line(base,(xx,324),(xx+43,324),(165,186,200),4,cv2.LINE_AA)
    # subtly textured road
    noise=rng.normal(0,1.8,(H,W,1)).astype(np.float32)
    base+=noise
    # small planters and horizon lamps
    for xx in [35,176,448,595]:
        cv2.rectangle(base,(xx-15,214),(xx+15,226),(60,79,87),-1)
        cv2.circle(base,(xx,210),11,(74,124,101),-1,cv2.LINE_AA)
        cv2.line(base,(xx,225),(xx,232),(90,100,107),2)
    # vignette just enough cinematic finish
    xx,yy=np.meshgrid(np.linspace(-1,1,W),np.linspace(-1,1,H))
    falloff=np.clip(1-0.17*(xx*xx+yy*yy),.65,1)
    base*=falloff[:,:,None]
    return np.uint8(np.clip(base,0,255))

def draw_runner(frame,t):
    # Running person with shoes, swinging arms, shadow; limbs kept connected via thick strokes.
    # Uneven movement: quick start, a period of running nearly in place,
    # then a final burst. Uniform sampling often picks near-duplicate poses.
    if t<0.15: progress=(t/0.15)*0.36
    elif t<0.57: progress=0.36+(t-0.15)/0.42*0.07
    else: progress=0.43+(t-0.57)/0.43*0.57
    cx=int(46+540*progress)
    phase=t*2*math.pi*5.0
    wave=math.sin(phase)
    cy=int(231 + 5*math.sin(phase*2))
    # road shadow
    cv2.ellipse(frame,(cx,286),(27,5),0,0,360,(45,59,67),-1,cv2.LINE_AA)
    hip=(cx,cy+8); shoulder=(cx+3,cy-33)
    neck=(cx+4,cy-40)
    head=(cx+7,cy-52)
    # far leg behind torso
    knee2=(cx-int(17*wave),cy+27)
    foot2=(cx-int(29*wave),cy+42)
    cv2.line(frame,hip,knee2,(68,71,74),10,cv2.LINE_AA)
    cv2.line(frame,knee2,foot2,(74,77,80),8,cv2.LINE_AA)
    cv2.line(frame,foot2,(foot2[0]+9,foot2[1]),(205,216,216),7,cv2.LINE_AA)
    # far arm
    el2=(cx-int(13*wave)-6,cy-19)
    hand2=(cx-int(20*wave)-10,cy-6)
    cv2.line(frame,shoulder,el2,(95,119,182),9,cv2.LINE_AA)
    cv2.line(frame,el2,hand2,(94,122,181),8,cv2.LINE_AA)
    # body t-shirt
    torso=np.array([[cx-13,cy-36],[cx+13,cy-36],[cx+9,cy+10],[cx-10,cy+10]],np.int32)
    cv2.fillPoly(frame,[torso],(79,144,234),cv2.LINE_AA)
    cv2.line(frame,(cx-11,cy-16),(cx+12,cy-16),(87,164,247),2,cv2.LINE_AA)
    # near leg
    knee=(cx+int(18*wave),cy+25)
    foot=(cx+int(30*wave),cy+42)
    cv2.line(frame,hip,knee,(40,57,72),10,cv2.LINE_AA)
    cv2.line(frame,knee,foot,(43,60,77),8,cv2.LINE_AA)
    cv2.line(frame,foot,(foot[0]+10,foot[1]),(206,222,234),7,cv2.LINE_AA)
    # near arm
    elbow=(cx+int(16*wave)+6,cy-17)
    hand=(cx+int(24*wave)+8,cy-30)
    cv2.line(frame,shoulder,elbow,(68,125,212),9,cv2.LINE_AA)
    cv2.line(frame,elbow,hand,(60,125,210),8,cv2.LINE_AA)
    cv2.circle(frame,hand,5,(145,171,214),-1,cv2.LINE_AA)
    # head and hair
    cv2.circle(frame,head,13,(150,183,221),-1,cv2.LINE_AA)
    cv2.ellipse(frame,(cx+6,cy-58),(13,8),0,175,360,(37,52,67),-1,cv2.LINE_AA)
    cv2.circle(frame,(cx+12,cy-51),1,(38,48,56),-1,cv2.LINE_AA)


def main():
    ROOT.joinpath('assets').mkdir(exist_ok=True)
    path=ROOT/'assets'/'demo_runner.mp4'
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),FPS,(W,H))
    if not writer.isOpened():
        raise RuntimeError('OpenCV MP4 encoder unavailable')
    bg=make_background()
    for i in range(N):
        frame=bg.copy()
        draw_runner(frame,i/(N-1))
        writer.write(frame)
    writer.release()
    # For broad browser support, transcode OpenCV's MPEG-4 Part 2 to H.264 when ffmpeg exists.
    if shutil.which('ffmpeg'):
        converted=path.with_name('demo_runner_h264.mp4')
        cmd=['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(path),
             '-c:v','libx264','-pix_fmt','yuv420p','-crf','22','-preset','fast',
             '-movflags','+faststart',str(converted)]
        try:
            subprocess.run(cmd,check=True,timeout=120)
            converted.replace(path)
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired):
            converted.unlink(missing_ok=True)
    print('Generated',path,round(path.stat().st_size/1024),'KB')

if __name__=='__main__':main()
