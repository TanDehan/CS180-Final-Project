"""Dual-output workflow must keep the original input for normal-speed superspeed."""
from pathlib import Path
from timeweave import video


def test_dual_dispatch_keeps_original_source_and_separate_names(monkeypatch, tmp_path):
    seen = []
    source = tmp_path / 'original.mov'
    source.write_bytes(b'source')

    def fake_render(src, folder, count=8, threshold=25, activate=False,
                    people_only=False, extraction_model='default',
                    video_filename='trail.mp4', stages_filename='stages.mp4'):
        seen.append((src, activate, extraction_model, video_filename, stages_filename))
        (Path(folder) / video_filename).write_bytes(b'video')
        (Path(folder) / stages_filename).write_bytes(b'stages')
        return {'video': video_filename, 'inspection': {'video': stages_filename},
                'activation_window': (1, 3) if activate else None}

    monkeypatch.setattr(video, 'process_trail_video', fake_render)
    result = video.process_dual_trail_video(source, tmp_path, count=3, extraction_model='sam_fast')
    assert len(seen) == 2
    assert [t[0] for t in seen] == [source, source]
    assert [t[1] for t in seen] == [True, False]
    assert [t[2] for t in seen] == ['sam_fast', 'sam_fast']
    assert len({t[3] for t in seen}) == len({t[4] for t in seen}) == 2
    assert result['outputs']['activation']['video'] == 'activation.mp4'
    assert result['outputs']['superspeed']['video'] == 'superspeed.mp4'
    assert (tmp_path / 'activation.mp4').is_file()
    assert (tmp_path / 'superspeed.mp4').is_file()


def test_demo_both_api_and_homepage(monkeypatch, tmp_path):
    import server
    from tests.test_api import request

    def fake_both(src, out, count, threshold, people_only, extraction_model):
        out.mkdir(exist_ok=True, parents=True)
        details = {}
        for name in ('activation', 'superspeed'):
            video_file = f'{name}.mp4'
            stages_file = f'{name}_stages.mp4'
            (out / video_file).write_bytes(b'MP4-TEST')
            (out / stages_file).write_bytes(b'STAGES')
            details[name] = {'video': video_file, 'inspection': {'video': stages_file}}
        return {'outputs': details, 'video': details['activation']['video']}

    monkeypatch.setattr(server, 'process_dual_trail_video', fake_both)
    html = request('GET', '/').text
    assert 'Generate both videos' in html
    assert 'superspeedPreview' in html
    result = request('POST', '/api/demo', data={'output_mode': 'both'}).json()
    job = result['job_id']
    try:
        assert set(result['outputs']) == {'activation', 'superspeed'}
        for item in result['outputs'].values():
            assert request('GET', f'/results/{job}/' + item['video']).status_code == 200
            assert request('GET', f'/results/{job}/' + item['inspection']['video']).status_code == 200
    finally:
        request('DELETE', f'/api/results/{job}')


def test_activation_window_uses_original_timeline():
    from timeweave.activation import activation_window
    start, end = activation_window(30, 7.6666666667)
    assert start == 34 / 30
    assert end == 196 / 30
    assert 0 < start < end < 7.6666666667


def test_activation_video_uses_original_source(monkeypatch, tmp_path):
    """Activation must not create any retimed file before decoding frames."""
    from timeweave import video
    import numpy as np

    src = tmp_path / 'source.mp4'
    src.write_bytes(b'original')
    frame = np.zeros((32, 48, 3), dtype=np.uint8)
    seen = []

    def fake_load(source, **kwargs):
        seen.append(Path(source))
        return [frame] * 4, [0., .25, .5, .75], {
            'fps': 4., 'original_frame_count': 4
        }

    class FakeCameraPath:
        def __init__(self, frames):
            self.frames = frames

    class FakeStages:
        def __init__(self, path, width, height, fps):
            self.tile_w, self.tile_h, self.details = width, height, []
            self.path = Path(path)

    def fake_render(source, path, times, fps, count, threshold, silent, window,
                    limit, last_color_frame, stages, people_only, sam, expected_duration):
        assert source == src
        assert window == video.activation_window(fps, 1)
        assert limit == video.MAX_SECONDS
        assert expected_duration > 0
        Path(silent).write_bytes(b'fake')
        stages.path.write_bytes(b'fake')
        return 4, 4, 0, 2, False, 0

    def fake_run(cmd, **kwargs):
        # Remux output is allowed. Preparing a slowed source is not.
        assert '-vf' not in cmd and '-af' not in cmd
        Path(cmd[-1]).write_bytes(b'fake output')

    monkeypatch.setattr(video, 'load_frames', fake_load)
    monkeypatch.setattr(video, 'CameraPath', FakeCameraPath)
    monkeypatch.setattr(video, 'StageRecorder', FakeStages)
    monkeypatch.setattr(video, '_render_frames', fake_render)
    monkeypatch.setattr(video.subprocess, 'run', fake_run)
    result = video.process_trail_video(src, tmp_path/'out', activate=True)
    assert seen == [src]
    assert result['duration'] == 1.0
    assert result['activation_window'] == (.25, .75)
    assert (tmp_path/'out'/'trail.mp4').is_file()
