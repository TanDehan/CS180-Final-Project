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


def test_activation_interpolation_defaults_to_blend(monkeypatch, tmp_path):
    from timeweave import activation
    captured = []

    def mock_run(cmd, **kwargs):
        captured.append(cmd)
    monkeypatch.setattr(activation.subprocess, 'run', mock_run)
    monkeypatch.delenv('TIMEWEAVE_INTERPOLATION', raising=False)
    activation.retime('input.mov', tmp_path/'retimed.mp4', 30, 5)
    filt = captured[0][captured[0].index('-vf') + 1]
    assert 'mi_mode=blend' in filt
    assert 'mi_mode=mci' not in filt
