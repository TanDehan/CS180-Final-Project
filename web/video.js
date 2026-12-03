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
function updateModeHelp() {
    const activation = get('activate').checked;
    get('modeHelp').textContent = activation
        ? 'Activation: half-speed, persistent textured copies, lime scene / mint subject, plus a gentle follow-camera zoom.'
        : 'Superspeed: original colors and duration, one soft subject-color streak which accelerates inward at the end; no zoom.';
    get('countTitle').style.opacity = activation ? '1' : '0.55';
    get('count').disabled = !activation;
}
get('activate').onchange = updateModeHelp;
updateModeHelp();
get('controls').onsubmit = async event => {
    event.preventDefault();
    const useSample = sample;
    const file = get('source').files[0];
    if (get('inputs').disabled || (!useSample && !file)) return;
    const form = new FormData();
    form.set('output_mode', get('activate').checked ? 'activation' : 'video');
    form.set('moments', get('count').value);
    form.set('people_only', get('subjectMode').value === 'person');
    form.set('extraction_model', get('extractionModel').value);
    form.set('threshold', get('threshold').value);
    if (!useSample) form.set('file', file);
    get('inputs').disabled = true;
    const model = get('extractionModel');
    get('status').textContent = model.value === 'default'
        ? 'Rendering the motion trail…' : 'Rendering with ' + model.selectedOptions[0].text + '…';
    try {
        const response = await fetch(useSample ? '/api/demo' : '/api/process', {method:'POST', body:form});
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || 'Rendering failed.');
        const previous = jobId;
        jobId = data.job_id;
        const base = '/results/' + jobId + '/';
        const url = base + data.video;
        get('preview').src = url;
        openInspection(data, base);
        openVideoFlow(data, base + data.inspection.video, useSample ? 'Sample runner' : file.name);
        get('download').href = url;
        get('download').hidden = false;
        const method = data.sam_resolution ?
            'SAM 2.1 Tiny tracked the subject on ' + data.sam_matte_frames + ' of ' + data.frames + ' frames.' :
            data.person_model_loaded ? 'Person model loaded · confirmed on ' + data.person_matte_frames + ' of ' + data.frames + ' frames.' :
            'Motion-only extraction. Install requirements.txt to enable MediaPipe refinement.';
        const effect = data.activation_window
            ? 'Activation: persistent textured poses · peak visible ' + data.peak_visible_afterimages + ' · follow-camera 1.12×.'
            : 'Superspeed: one continuous original-color streak · normal-speed footage.';
        get('status').textContent = data.duration.toFixed(1) + ' seconds rendered. ' + effect + ' ' + method;
        if (previous) fetch('/api/results/' + previous, {method:'DELETE'}).catch(() => {});
    } catch (error) {
        get('status').textContent = error.message;
    } finally {
        get('inputs').disabled = false;
    }
};
