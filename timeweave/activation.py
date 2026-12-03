"""Create a half-speed section before extracting or coloring silhouettes."""
import subprocess
import os

import imageio_ffmpeg


def retime(source, destination, fps, duration):
    # Snap the cut points to the output cadence for consistent audio timing.
    frames = max(3, round(duration * fps))
    start = max(1, round(frames * 0.15)) / fps
    end = min(frames - 1, round(frames * 0.85)) / fps
    active_frames = round((end - start) * fps)
    # Outside the activation window use every other interpolated frame.
    first, last = round(2 * start * fps), round(2 * end * fps)
    # Blend is much faster than motion-compensated MCI on a Windows CPU.
    # For higher quality at a substantial speed cost set
    # TIMEWEAVE_INTERPOLATION=mci; dup is the quickest alternative.
    interpolation = os.environ.get("TIMEWEAVE_INTERPOLATION", "blend").lower()
    if interpolation not in {"blend", "dup", "mci"}:
        raise ValueError("TIMEWEAVE_INTERPOLATION must be blend, dup, or mci")
    method = f"mi_mode={interpolation}"
    if interpolation == "mci":
        method += ":me_mode=bidir"
    video = (
        "scale=w='min(iw,640)':h=-2,setsar=1,"
        f"fps={fps},tpad=stop_mode=clone:stop_duration={3/fps},"
        f"minterpolate=fps={2*fps}:{method},"
        f"select='lt(n,{2*frames})*(between(n,{first},{last-1})+not(mod(n,2)))',"
        f"setpts=N/({fps}*TB),pad=ceil(iw/2)*2:ceil(ih/2)*2"
    )
    audio = (
        f"apad,atrim=duration={frames/fps},asplit=3[a][b][c];"
        f"[a]atrim=end={start},asetpts=PTS-STARTPTS[x];"
        f"[b]atrim=start={start}:end={end},asetpts=PTS-STARTPTS,atempo=0.5,"
        f"apad,atrim=duration={2*(end-start)}[y];"
        f"[c]atrim=start={end},asetpts=PTS-STARTPTS[z];"
        "[x][y][z]concat=n=3:v=0:a=1"
    )
    subprocess.run([
        imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-i", str(source),
        "-map", "0:v:0", "-map", "0:a:0?", "-vf", video, "-af", audio, "-r", str(fps),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-c:a", "aac",
        "-t", str((frames+active_frames)/fps), str(destination),
    ], check=True, capture_output=True)
    return start, start + 2*(end-start)
