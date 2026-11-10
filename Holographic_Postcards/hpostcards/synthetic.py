"""Procedural two-view scenes with independent compositing ground truth.
These scenes are TEST FIXTURES, not the Middlebury dataset or real photographs.
"""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFilter
from .core import write_image

W,H=700,440

def synthetic_scene(seed=0):
    rng=np.random.default_rng(seed)
    palettes=[((18,32,67),(239,140,110),(75,90,135)),
              ((16,38,58),(243,183,122),(73,125,121)),
              ((17,22,49),(198,94,137),(63,69,109))]
    sky,sun,far=palettes[seed%len(palettes)]
    bg=np.zeros((H,W,3),np.uint8)
    for y in range(H):
        t=y/H
        color=np.array(sky)*(1-t*.65)+np.array(sun)*(t*.65)
        bg[y,:,:]=np.uint8(np.clip(color+2*rng.normal(size=(W,1)),0,255))
    base=Image.fromarray(bg,'RGB').convert('RGBA')
    d=ImageDraw.Draw(base,'RGBA')
    # Big glowing celestial object, hills and distant silhouettes.
    sx=525-seed*100; sy=125+seed*14
    for rad in range(85,30,-8): d.ellipse((sx-rad,sy-rad,sx+rad,sy+rad),fill=(255,177,126,max(0,22-(85-rad)//5)))
    d.ellipse((sx-32,sy-32,sx+32,sy+32),fill=(255,201,154,255))
    for k in range(2):
        line=[(-30,H*.67+k*35)]
        for xx in range(0,W+60,45): line.append((xx,int(H*(.63+k*.09)+20*np.sin(xx/60.+seed+k))))
        line.extend([(W+40,H),(0,H)])
        d.polygon(line,fill=(*far,255) if k==0 else (36,65,86,255))
    # Decorative window skyline in background as one continuous plane.
    for k in range(16):
        x=int(k*48-20+rng.integers(-12,12)); top=int(rng.integers(175,295))
        c=(int(24+rng.integers(0,30)),int(39+rng.integers(0,25)),int(64+rng.integers(0,30)),255)
        d.rectangle((x,top,x+int(rng.integers(30,60)),H),fill=c)
        for yy in range(top+14,H-25,22):
            for wx in range(x+10,x+55,15):
                if rng.random()>.35: d.rectangle((wx,yy,wx+6,yy+10),fill=(248,174+int(rng.integers(0,55)),117,220))
    layers=[]
    # Layer at mid-depth: street lamps / balustrades or pavilion.
    mid=Image.new('RGBA',(W,H),(0,0,0,0)); md=ImageDraw.Draw(mid,'RGBA')
    md.polygon([(0,385),(W,370),(W,H),(0,H)],fill=(46,75,81,255))
    md.line((0,383,W,369),fill=(218,161,125,255),width=7)
    for x in range(10,W,94):
        md.rectangle((x,365,x+11,H),fill=(102,108,116,255))
        md.ellipse((x-7,357,x+17,375),fill=(225,170,109,255))
    layers.append((mid,15.0+seed*2))
    # Large foreground architectural or botanical object, with hard occlusion boundaries.
    fg=Image.new('RGBA',(W,H),(0,0,0,0)); fd=ImageDraw.Draw(fg,'RGBA')
    x0=145+seed*38
    fd.polygon([(x0,80),(x0+94,55),(x0+118,370),(x0+18,H)],fill=(33,44,62,255))
    fd.line([(x0+17,77),(x0+35,345)],fill=(204,146,103,255),width=6)
    for yy in range(112,350,43):
        fd.rounded_rectangle((x0+33,yy,x0+90,yy+23),radius=5,fill=(247,165,102,255))
        fd.rectangle((x0+38,yy+4,x0+83,yy+18),fill=(55,77,96,255))
    for x in [W-110,30]:
        fd.line([(x,H),(x-5,H-115)],fill=(80,49,50,255),width=17)
        for k in range(10):
            yy=H-115+k*6
            rad=38-k*1.6
            fd.ellipse((x-rad-10,yy-rad*.45,x+rad+10,yy+rad*.55),fill=(16+int(k*2),84+int(k*2),80,240))
    layers.append((fg,45.0+seed*5))
    # Small very close layer, varying per scene to add parallax.
    close=Image.new('RGBA',(W,H),(0,0,0,0)); cd=ImageDraw.Draw(close,'RGBA')
    bx=510-seed*74; by=330
    cd.ellipse((bx-42,by-50,bx+44,by+18),fill=(188,103,85,255))
    cd.polygon([(bx-32,by-20),(bx+33,by-20),(bx+27,by+82),(bx-24,by+82)],fill=(174,95,91,255))
    cd.ellipse((bx-32,by+72,bx+27,by+84),fill=(111,65,70,255))
    for j in range(5):
        angle=float(j*2.4)
        x2=bx+int(np.cos(angle)*46); y2=by-63-int(j%2*20)
        cd.line((bx,by-42,x2,y2),fill=(84,132,82,255),width=5)
        cd.ellipse((x2-19,y2-11,x2+19,y2+11),fill=(38+int(j*9),123+int(j*7),91,245))
    layers.append((close,66.0+seed*3))

    def compose(pose):
        out=base.copy()
        disp=np.ones((H,W),np.float32)*2.0
        # Base texture remains visible at screen border; for ground truth the base is planar.
        for layer,di in layers:
            shift=int(round(-pose*di))
            out.alpha_composite(layer,(shift,0))
            arr=np.asarray(layer.getchannel('A'))>127
            if shift<0:
                dst=arr[:,-shift:]
                disp[:,:W+shift][dst]=di
            elif shift>0:
                dst=arr[:,:W-shift]
                disp[:,shift:][dst]=di
            else: disp[arr]=di
        return np.asarray(out.convert('RGB')),disp
    l,d0=compose(0.)
    r,_=compose(1.)
    return l,d0,r


def build_demo(folder:Path|str, seeds=(0,1,2)):
    folder=Path(folder)
    names=['Twilight Terrace','Riverside Garden','Rose City']
    folders=[]
    for seed in seeds:
        p=folder/names[seed].lower().replace(' ','_')
        p.mkdir(parents=True,exist_ok=True)
        img,disp,target=synthetic_scene(seed)
        write_image(p/'im0.png',img)
        np.save(p/'disp0.npy',disp)
        write_image(p/'im1.png',target)
        folders.append(p)
    return folders
