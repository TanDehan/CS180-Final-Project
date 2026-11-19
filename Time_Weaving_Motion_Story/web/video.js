'use strict';
const get = id => document.getElementById(id);
let sample = false;
let jobId = null;

function chooseSource(useSample) {
    sample = useSample;
    if (sample) get('source').value = '';
    get('subjectMode').value = sample ? 'auto' : 'person';
    const file = get('source').files[0];
    const tooLarge = file && file.size > 120 * 1024 * 1024;
    get('generate').disabled = (!file && !sample) || tooLarge;
    get('status').textContent = tooLarge ? 'Trim your clip to 120 MB or less.'
        : sample ? 'Sample runner selected.' : file ? file.name : 'Choose a clip.';
}

get('source').onchange = () => chooseSource(false);
get('sample').onclick = () => chooseSource(true);
get('count').oninput = () => { get('countLabel').value = get('count').value; };
get('controls').onsubmit = async event => {
    event.preventDefault();
    const form = new FormData();
    form.set('output_mode', get('activate').checked ? 'activation' : 'video');
    form.set('moments', get('count').value);
    form.set('people_only', get('subjectMode').value === 'person');
    form.set('threshold', get('threshold').value);
    if (!sample) form.set('file', get('source').files[0]);
    get('inputs').disabled = true;
    get('status').textContent = 'Rendering the motion trail…';
    try {
        const response = await fetch(sample ? '/api/demo' : '/api/process', {method:'POST', body:form});
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || 'Rendering failed.');
        const previous = jobId;
        jobId = data.job_id;
        const url = '/results/' + jobId + '/' + data.video;
        get('preview').src = url;
        openInspection(data, '/results/' + jobId + '/');
        get('download').href = url;
        get('download').hidden = false;
        const method = data.person_model_loaded ?
            'Person model loaded · confirmed on ' + data.person_matte_frames + ' of ' + data.frames + ' frames.' :
            'Motion-only extraction. Install requirements-person.txt to enable full-body refinement.';
        get('status').textContent = data.duration.toFixed(1) + ' seconds rendered. Requested ' + data.afterimages + ' afterimages · peak drawn ' + data.peak_visible_afterimages + '. ' + method;
        if (previous) fetch('/api/results/' + previous, {method:'DELETE'}).catch(() => {});
    } catch (error) {
        get('status').textContent = error.message;
    } finally {
        get('inputs').disabled = false;
    }
};
