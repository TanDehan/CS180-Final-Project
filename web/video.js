'use strict';
const get = id => document.getElementById(id);
let sample = false;
let jobId = null;
let latestOutput = null;
let latestBase = null;
let rendering = false;
let tuning = false;

function updateGenerate() {
    const file = get('source').files[0];
    const points = window.selectedSubjectPoints?.() || [];
    get('autoTune').disabled = rendering || tuning || (!file && !sample) || Boolean(file && file.size > 120 * 1024 * 1024) || !points.some(p => p.label === 1);
    get('generate').disabled = rendering || tuning || !get('actorSpeed').validity.valid || !get('worldSpeed').validity.valid || !get('superspeed').validity.valid || (!file && !sample)
        || Boolean(file && file.size > 120 * 1024 * 1024)
        || !points.some(point => point.label === 1);
}
function chooseSource(useSample) {
    sample = useSample;
    if (sample) get('source').value = '';
    const file = get('source').files[0];
    const tooLarge = file && file.size > 120 * 1024 * 1024;
    get('status').textContent = tooLarge ? 'Trim your clip to 120 MB or less.'
        : sample ? 'Sample runner selected. Mark the primary subject.'
        : file ? file.name + ' — mark the primary subject.' : 'Choose a clip.';
    window.loadSelectionSource(file, sample);
    updateGenerate();
}
get('source').onchange = () => chooseSource(false);
get('sample').onclick = () => chooseSource(true);
// The number fields remain authoritative and support exact fractional speeds.
function updateSpeedFeedback() {
    const actor = get('actorSpeed'), world = get('worldSpeed'), fast = get('superspeed');
    const a = actor.valueAsNumber, w = world.valueAsNumber;
    const valid = actor.validity.valid && world.validity.valid && fast.validity.valid;
    const message = !valid
        ? 'Enter primary speed from 0.25× to 4×, world speed from 0× to 1×, and superspeed from 1.5× to 6×.'
        : w === 0 ? 'The world is frozen during activation.'
        : a <= w ? 'For a Sandevistan effect, set primary speed higher than world speed.'
        : `The primary subject moves ${(a / w).toLocaleString(undefined, {maximumFractionDigits: 2})}× as fast as the world.`;
    get('speedFeedback').textContent = message + (valid && fast.valueAsNumber <= a
        ? ' For a faster return, set superspeed higher than primary subject speed.' : '');
    updateGenerate();
}
for (const id of ['actorSpeed', 'worldSpeed', 'superspeed']) {
    const number = get(id), range = get(id + 'Range');
    number.addEventListener('input', () => {
        if (number.validity.valid) range.value = number.value;
        updateSpeedFeedback();
    });
    range.addEventListener('input', () => {
        number.value = range.value;
        updateSpeedFeedback();
    });
}
get('resetSpeeds').onclick = () => {
    get('autoTuneStatus').textContent = 'Defaults restored. Auto-tune is optional.';
    get('actorSpeed').value = get('actorSpeedRange').value = '1';
    get('worldSpeed').value = get('worldSpeedRange').value = '0.1';
    get('superspeed').value = get('superspeedRange').value = '3';
    updateSpeedFeedback();
};
get('autoTune').onclick = async () => {
    const file = get('source').files[0];
    const points = window.selectedSubjectPoints();
    if (tuning || rendering || (!file && !sample) || !points.some(p => p.label === 1)) return;
    const form = new FormData();
    for (const [key,value] of Object.entries({subject_points:JSON.stringify(points),selection_time:window.selectedSubjectTime(),clip_mode:get('clipMode').value,quick_preview:get('quickPreview').checked})) form.set(key,value);
    const begin=get('clipStart').value, finish=get('clipEnd').value;
    if (begin || finish) {
        if (!begin || !finish || Number(finish)<=Number(begin) || Number(finish)-Number(begin)>25 || window.selectedSubjectTime()<Number(begin) || window.selectedSubjectTime()>=Number(finish)) {
            get('autoTuneStatus').textContent='Choose a valid clip range containing your selection.'; return;
        }
        form.set('clip_start',begin); form.set('clip_end',finish);
    }
    tuning=true; get('inputs').disabled=true; updateGenerate();
    get('autoTuneStatus').textContent='Analyzing source motion and action length…';
    try {
        if (sample) {
            const asset=await fetch('/assets/demo_runner.mp4');
            if (!asset.ok) throw new Error('Could not load the sample runner.');
            form.set('file',await asset.blob(),'demo_runner.mp4');
        } else form.set('file',file);
        const response=await fetch('/api/auto-tune',{method:'POST',body:form});
        const data=await response.json();
        if (!response.ok) throw new Error(typeof data.detail==='string'?data.detail:'Speed analysis failed.');
        for (const [id,key] of [['actorSpeed','actor_speed'],['worldSpeed','world_speed'],['superspeed','superspeed']]) {
            get(id).value=get(id+'Range').value=String(data[key]);
        }
        get('autoTuneStatus').textContent=`Suggested speeds applied. Estimated replay: ${data.estimated_replay_seconds.toFixed(2)} s. ${data.warning || 'Motion and duration heuristic; review the rendered result.'}`;
    } catch (error) { get('autoTuneStatus').textContent=error.message; }
    finally { tuning=false; get('inputs').disabled=false; updateSpeedFeedback(); }
};
updateSpeedFeedback();
get('count').oninput = () => { get('countLabel').value = get('count').value; };
document.addEventListener('subject-selection-change', updateGenerate);
get('inspectHere').onclick = () => {
    if (latestOutput?.inspection) openInspection(latestOutput, latestBase, get('preview'), true);
};

get('controls').onsubmit = async event => {
    event.preventDefault();
    const file = get('source').files[0];
    const points = window.selectedSubjectPoints();
    if (rendering || tuning || (!file && !sample) || !points.some(point => point.label === 1)
        || !get('actorSpeed').validity.valid || !get('worldSpeed').validity.valid || !get('superspeed').validity.valid) return;
    if (file && file.size > 120 * 1024 * 1024) return;
    const form = new FormData();
    // The stable v5.2 look and ending are the single video workflow.
    for (const [key, value] of Object.entries({
        export_mode: get('exportMode').value, output_mode: 'activation', world_mode: 'independent', ending_mode: 'converge',
        camera_mode: 'original', ghost_style: 'anime_bold', grade_style: 'cinematic',
        actor_speed: get('actorSpeed').value, world_speed: get('worldSpeed').value, superspeed: get('superspeed').value, superspeed_strategy: get('superspeedStrategy').value,
        world_interpolation: get('worldInterpolation').value, quick_preview: get('quickPreview').checked,
        clip_mode: get('clipMode').value, trim_quiet_outro: get('trimQuietOutro').checked,
        subject_points: JSON.stringify(points), selection_time: window.selectedSubjectTime(),
        moments: get('count').value, extraction_model: get('extractionModel').value
    })) form.set(key, value);
    const begin = get('clipStart').value;
    const finish = get('clipEnd').value;
    if (begin || finish) {
        if (!begin || !finish || Number(finish) <= Number(begin) || Number(finish) - Number(begin) > 25) {
            get('status').textContent = 'Enter a valid start and end time (up to 25 seconds).';
            return;
        }
        const seed = window.selectedSubjectTime();
        if (seed < Number(begin) || seed >= Number(finish)) {
            get('status').textContent = 'Choose a selection frame inside your clip range.';
            return;
        }
        form.set('clip_start', begin);
        form.set('clip_end', finish);
    }
    rendering = true;
    get('inputs').disabled = true;
    get('generate').textContent = 'Rendering…';
    updateGenerate();
    get('status').textContent = 'Tracking subjects with SAM and rendering the motion trail…';
    try {
        if (sample) {
            const asset = await fetch('/assets/demo_runner.mp4');
            if (!asset.ok) throw new Error('Could not load the sample runner. Upload your own video instead.');
            form.set('file', await asset.blob(), 'demo_runner.mp4');
        } else form.set('file', file);
        const response = await fetch('/api/process', {method:'POST', body:form});
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || 'Rendering failed.');
        const slow = data.outputs?.activation || data;
        if (!slow?.video || !data.job_id) throw new Error('The server returned an unexpected result.');
        const previous = jobId;
        jobId = data.job_id;
        const base = '/results/' + jobId + '/';
        latestOutput = slow;
        latestBase = base;
        get('preview').src = base + slow.video;
        get('download').href = base + slow.video;
        get('download').hidden = data.export_mode !== 'combined';
        const exports = data.exports || {};
        get('separateExports').hidden = !Object.keys(exports).length;
        for (const key of ['ghost','speed']) {
            const item=exports[key], player=get(key+'Video');
            get(key+'Export').hidden=!item;
            if (item) { player.src=base+item.video; get(key+'Download').href=base+item.video; }
            else { player.pause(); player.removeAttribute('src'); player.load(); }
        }
        get('inspectHere').hidden = !slow.inspection;
        const layers = slow.diagnostic_video;
        get('layersOnlyOutput').hidden = !layers;
        get('layersOnlyOutput').open = false;
        if (layers) {
            get('layersOnlyPreview').src = base + layers;
            get('downloadLayersOnly').href = base + layers;
        } else {
            get('layersOnlyPreview').pause();
            get('layersOnlyPreview').removeAttribute('src');
            get('layersOnlyPreview').load();
        }
        if (slow.inspection) {
            openInspection(slow, base, get('preview'));
            openVideoFlow(slow, base + slow.inspection.video, sample ? 'Sample runner' : file.name);
            get('renderFlow').open = false;
        } else {
            get('inspector').hidden = true;
            get('renderFlow').hidden = true;
        }
        const summary = `${slow.duration.toFixed(1)} s · ${slow.fps} fps · ${slow.peak_visible_afterimages} peak afterimages`
            + (slow.sam_resolution ? ` · SAM ${slow.sam_resolution}px` : '')
            + (slow.superspeed_recovery_frames > 0 ? ` · ${slow.superspeed_recovery_duration.toFixed(2)} s superspeed return${Number.isFinite(slow.superspeed_average_applied) ? ` (${slow.superspeed_average_applied.toFixed(2)}× average)` : ''}${slow.superspeed_mode === 'primary_action_replay' ? ' · primary-only / world 1×' : slow.superspeed_mode === 'full_action_replay' ? ' · full action replay' : slow.superspeed_mode === 'replay' ? ' · accelerated replay' : ''}` : ' · no superspeed return');
        get('renderSummary').textContent = summary;
        get('renderSummary').hidden = false;
        const warning = slow.world_warning || '';
        const secondaryWarning = points.some(p => p.label === 0) ? (slow.opponent_tracking_warning || '') : '';
        get('status').textContent = ['Video ready.', (['speed','both'].includes(data.export_mode) && !exports.speed ? 'No accelerated frames available for separate superspeed export.' : ''), warning, slow.superspeed_warning || '', secondaryWarning].filter(Boolean).join(' ');
        if (previous) fetch('/api/results/' + previous, {method:'DELETE'}).catch(() => {});
    } catch (error) {
        get('status').textContent = error.message;
    } finally {
        rendering = false;
        get('inputs').disabled = false;
        get('generate').textContent = 'Generate video';
        updateGenerate();
    }
};
