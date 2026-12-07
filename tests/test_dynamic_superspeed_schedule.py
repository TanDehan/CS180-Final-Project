"""Regression checks for independent flash and accelerated source playback."""
import math
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from timeweave import independent as ind


def synthetic(n=48):
    rng = np.random.default_rng(72)
    bg = rng.integers(40, 160, (80, 128, 3), dtype=np.uint8)
    frames, masks = [], []
    for j in range(n):
        image = bg.copy()
        mask = np.zeros(bg.shape[:2], np.uint8)
        x = 8 + min(95, round(95 * j / max(1,n-8)))
        cv2.rectangle(mask, (x, 25), (x+11, 57), 255, -1)
        image[mask > 0] = (220, 190, 100)
        frames.append(image)
        masks.append(mask)
    return frames, masks, bg


def test_dynamic_sampling():
    for fps in (12, 15, 24, 30, 60):
        for span in range(0, 201):
            counts = []
            for speed in (1.5, 2., 3., 4., 5., 6.):
                idx = ind.superspeed_indices(7, 7+span, fps, speed)
                if span < 3:
                    assert idx == []
                    continue
                assert idx[0] == 7
                assert all(b > a for a,b in zip(idx,idx[1:]+[7+span]))
                assert len(idx) < span
                assert len(idx) >= min(span-1,math.ceil(.25*fps))
                counts.append(len(idx))
            assert counts == sorted(counts, reverse=True)


@pytest.mark.parametrize('fps,clip,world,actor,fast,coverage,end', [
    (24, 'full', .1, 1., 3., 1., 1.4),
    (24, 'highlight', .1, 1., 6., 1., 1.4),
    (24, 'full', .1, 1., 6., .1, 1.4), # low background coverage
    (24, 'full', .95, 1., 6., 1., 1.4), # tiny lag, still full replay
    (24, 'full', 1., 1., 3., 1., 1.4), # no lag, still full replay
    (12, 'full', .1, 1., 3., 1., 1.4),
    (24, 'full', .1, 2., 4., 1., 1.4),
    (24, 'full', .95, 1., 6., 1., 47/24), # action ends on last source frame
])
def test_render_schedule(tmp_path, fps, clip, world, actor, fast, coverage, end):
    frames, masks, bg = synthetic()
    def plate(*args,**kw):
        return ind.Plate(bg.copy(), coverage, np.zeros(bg.shape[:2],np.uint8))
    with patch.object(ind,'clean_plate',side_effect=plate):
        result = ind.render_selected_from_arrays(frames,masks,tmp_path/'out.mp4',fps,
            start=.25,end=end,world_speed=world,actor_speed=actor,superspeed=fast,
            ending_mode='converge',clip_mode=clip,world_interpolation='nearest',
            stages_path=tmp_path/'stages.mp4',trim_quiet_outro=True)
    timeline = result['inspection']['frames']
    assert len(timeline) == result['frames']
    assert result['flash_post_frames'] == (2 if fps>=18 else 1)
    flash = round(result['flash_splice_start']*fps)
    visible = flash + result['flash_post_frames']
    assert all(x['flash_frame'] and not x['superspeed_recovery'] for x in timeline[flash:visible])
    idx = result['superspeed_source_indices']
    sync = round(result['superspeed_sync_source_time']*fps)
    if idx:
        assert round(result['superspeed_recovery_start']*fps) == visible
        assert all(x['superspeed_recovery'] and not x['flash_frame'] for x in timeline[visible:visible+len(idx)])
        assert [x['actor_frame'] for x in timeline[visible:visible+len(idx)]] == idx
        assert all(x['world_frame'] == x['actor_frame'] for x in timeline[flash:])
        assert timeline[flash]['actor_frame'] == idx[0]
        assert result['superspeed_average_applied'] > 1
        assert result['superspeed_mode'] == 'full_action_replay'
        assert idx[0] == round(.25*fps)
        assert sync == min(len(frames)-1, round(end*fps))
        if len(idx) < math.ceil(.25*fps):
            assert result['superspeed_warning']
    else:
        assert result['superspeed_mode'] == 'none' and result['superspeed_warning']
    tail = timeline[visible+len(idx):]
    assert tail and [x['actor_frame'] for x in tail] == list(range(sync,sync+len(tail)))
    assert not any(x['superspeed_recovery'] or x['flash_frame'] for x in tail)
    cap = cv2.VideoCapture(str(tmp_path/'out.mp4'))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == len(timeline)
    cap.set(cv2.CAP_PROP_POS_FRAMES,flash)
    ok, peak = cap.read()
    assert ok and peak.mean()>235
    cap.set(cv2.CAP_PROP_POS_FRAMES,visible)
    ok, first = cap.read()
    assert ok and first.mean()<200 # visible burst is no longer under exposure pulse
    cap.release()


@pytest.mark.parametrize('with_audio', [True, False])
def test_process_audio_splice(tmp_path, with_audio):
    import imageio_ffmpeg
    import subprocess
    frames, masks, bg = synthetic()
    source = tmp_path/'source.mp4'
    silent = tmp_path/'silent.mp4'
    writer = imageio_ffmpeg.write_frames(str(silent), (128,80), fps=24, pix_fmt_in='bgr24', macro_block_size=1)
    writer.send(None)
    for frame in frames:
        writer.send(frame)
    writer.close()
    if with_audio:
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-loglevel','error','-y','-i',str(silent),'-f','lavfi','-i','sine=frequency=440:sample_rate=48000','-c:v','copy','-c:a','aac','-shortest',str(source)],check=True)
    else:
        silent.rename(source)
    class FakeTracker:
        def __init__(self,*args): pass
        def track(self,source,seed):
            for j,(t,f) in enumerate(source):
                yield t,f,masks[j]
    def plate(*args,**kw):
        return ind.Plate(bg.copy(),1.,np.zeros(bg.shape[:2],np.uint8))
    with patch.object(ind,'SamTracker',FakeTracker), patch.object(ind,'clean_plate',side_effect=plate):
        result=ind.process_selected_activation(source,tmp_path/'out',points=[{'x':.1,'y':.4,'label':1}],
                    start=.25,end=1.4,world_speed=.95,actor_speed=1.,superspeed=6.,ending_mode='converge',
                    quick_preview=False,world_interpolation='nearest')
    cap=cv2.VideoCapture(str(tmp_path/'out'/'trail.mp4'))
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == result['frames']
    cap.release()
    assert result['superspeed_recovery_frames'] >= 6
