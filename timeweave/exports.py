"""Export frame-accurate segments of the existing combined render, without retracking."""
from pathlib import Path
import subprocess
import imageio_ffmpeg


def export_segments(jobdir, result, mode):
    if mode not in {'combined','ghost','speed','both'}: raise ValueError('Unknown export mode.')
    if mode == 'combined': return {}
    root=Path(jobdir); source=root/result['video']; fps=float(result['fps']); count=int(result['frames'])
    n=int(result.get('superspeed_recovery_frames') or 0)
    # The split occurs AFTER all flash frames; normal outro belongs to neither effect.
    cut=round(result['superspeed_recovery_start']*fps) if n else round(result['flash_splice_start']*fps)+int(result['flash_post_frames'])
    if not 0 < cut <= count or cut+n>count: raise ValueError('Invalid export timeline.')
    out={}
    for key,name,lo,hi in [('ghost','ghost_activation.mp4',0,cut),('speed','superspeed.mp4',cut,cut+n)]:
        if mode not in {key,'both'} or hi<=lo: continue
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-i',str(source),
            '-map','0:v:0','-map','0:a:0?','-vf',f'trim=start_frame={lo}:end_frame={hi},setpts=PTS-STARTPTS',
            '-af',f'atrim=start={lo/fps}:end={hi/fps},asetpts=PTS-STARTPTS',
            '-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p','-c:a','aac','-movflags','+faststart',str(root/name)],check=True,capture_output=True)
        out[key]={'video':name,'frames':hi-lo,'duration':(hi-lo)/fps}
    return out
