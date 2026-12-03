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
let latestOutputs = null;
let latestBase = null;
let latestSourceName = null;
function inspectOutput(which) {
    if (!latestOutputs) return;
    const data = latestOutputs[which];
    const player = which === 'activation' ? get('preview') : get('superspeedPreview');
    openInspection(data, latestBase, player, true);
    openVideoFlow(data, latestBase + data.inspection.video, latestSourceName);
}
get('inspectHere').onclick = () => inspectOutput('activation');
get('inspectSuperspeed').onclick = () => inspectOutput('superspeed');
get('preview').addEventListener('play', () => get('superspeedPreview').pause());
get('superspeedPreview').addEventListener('play', () => get('preview').pause());
get('controls').onsubmit = async event => {
    event.preventDefault();
    const useSample = sample;
    const file = get('source').files[0];
    if (get('inputs').disabled || (!useSample && !file)) return;
    const form = new FormData();
    form.set('output_mode', 'both');
    form.set('moments', get('count').value);
    form.set('people_only', get('subjectMode').value === 'person');
    form.set('extraction_model', get('extractionModel').value);
    form.set('threshold', get('threshold').value);
    if (!useSample) form.set('file', file);
    get('inputs').disabled = true;
    const model = get('extractionModel');
    get('status').textContent = model.value === 'default'
        ? 'Rendering activation and superspeed videos…' : 'Rendering two videos with ' + model.selectedOptions[0].text + '. This may take some time…';
    try {
        const response = await fetch(useSample ? '/api/demo' : '/api/process', {method:'POST', body:form});
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || 'Rendering failed.');
        const previous = jobId;
        jobId = data.job_id;
        const base = '/results/' + jobId + '/';
        if (!data.outputs?.activation || !data.outputs?.superspeed) {
            throw new Error('The server returned only one video. Restart the server with the updated project.');
        }
        latestOutputs = data.outputs;
        latestBase = base;
        latestSourceName = useSample ? 'Sample runner' : file.name;
        const slow = data.outputs.activation;
        const fast = data.outputs.superspeed;
        get('preview').src = base + slow.video;
        get('superspeedPreview').src = base + fast.video;
        get('download').href = base + slow.video;
        get('downloadSuperspeed').href = base + fast.video;
        for (const id of ['download', 'downloadSuperspeed', 'inspectHere', 'inspectSuperspeed']) {
            get(id).hidden = false;
        }
        openInspection(slow, base, get('preview'));
        openVideoFlow(slow, base + slow.inspection.video, latestSourceName);
        get('status').textContent = 'Both videos are ready: Activation (' + slow.duration.toFixed(1)
            + ' seconds, ' + slow.peak_visible_afterimages + ' peak afterimages) and Superspeed ('
            + fast.duration.toFixed(1) + ' seconds, normal speed and original colors).'
            + (slow.sam_resolution ? ' SAM used at ' + slow.sam_resolution + 'px.' : ' Standard extraction used.');
        if (previous) fetch('/api/results/' + previous, {method:'DELETE'}).catch(() => {});
    } catch (error) {
        get('status').textContent = error.message;
    } finally {
        get('inputs').disabled = false;
    }
};
