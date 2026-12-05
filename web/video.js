'use strict';
const get = id => document.getElementById(id);
let sample = false;
let jobId = null;
let selectedSubject = null;
let previewUrl = null;
let maskPreviewUrl = null;
let drawingSubject = false;
let stillFrames = null;
let stillFrameIndex = 0;
const sourceVideo = get('sourcePreview');
const pickerCanvas = get('subjectCanvas');
const pickerCtx = pickerCanvas.getContext('2d');
let dragOrigin = null;
let dragCurrent = null;
const boxMin = 0.025;

function clearMaskPreview() {
    if (maskPreviewUrl) URL.revokeObjectURL(maskPreviewUrl);
    maskPreviewUrl = null;
    get('subjectMaskPreview').hidden = true;
    get('subjectMaskPreview').removeAttribute('src');
}
function exitDrawing() {
    drawingSubject = false;
    dragOrigin = dragCurrent = null;
    pickerCanvas.hidden = true;
    pickerCanvas.style.pointerEvents = 'none';
    sourceVideo.controls = !stillFrames;
    get('drawSubject').textContent = 'Draw selection box';
}
function clearTarget() {
    exitDrawing();
    selectedSubject = null;
    clearMaskPreview();
    get('verifySubject').disabled = true;
    get('subjectPickStatus').textContent = 'No subject selected. The system will choose automatically.';
}
function previewSource(file, useSample) {
    stillFrames = null;
    get('sourceStill').hidden = true;
    get('sourceFrameChoices').hidden = true;
    get('sourceFrameChoices').replaceChildren();
    sourceVideo.hidden = false;
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = file ? URL.createObjectURL(file) : null;
    sourceVideo.pause();
    sourceVideo.src = useSample ? '/assets/demo_runner.mp4' : (previewUrl || '');
    get('subjectPicker').hidden = !useSample && !file;
    clearTarget();
}
function chooseSource(useSample) {
    sample = useSample;
    if (sample) get('source').value = '';
    get('subjectMode').value = sample ? 'auto' : 'person';
    const file = get('source').files[0];
    previewSource(file, sample);
    const tooLarge = file && file.size > 120 * 1024 * 1024;
    get('generate').disabled = (!file && !sample) || tooLarge;
    get('status').textContent = tooLarge ? 'Trim your clip to 120 MB or less.'
        : sample ? 'Sample runner selected.' : file ? file.name : 'Choose a clip.';
}
function currentPickerTime() {
    return stillFrames ? stillFrames[stillFrameIndex].time : sourceVideo.currentTime;
}
function canvasPoint(event) {
    const rect = pickerCanvas.getBoundingClientRect();
    return {
        x: Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width)),
        y: Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height))
    };
}
function boxBetween(a,b) {
    return {
        x0: Math.min(a.x,b.x), y0: Math.min(a.y,b.y),
        x1: Math.max(a.x,b.x), y1: Math.max(a.y,b.y)
    };
}
function paintBox(box, finalized=false) {
    pickerCtx.clearRect(0, 0, pickerCanvas.width, pickerCanvas.height);
    if (!box) return;
    const x = box.x0*pickerCanvas.width, y = box.y0*pickerCanvas.height;
    const w = (box.x1-box.x0)*pickerCanvas.width;
    const h = (box.y1-box.y0)*pickerCanvas.height;
    pickerCtx.fillStyle = finalized ? 'rgba(63,245,193,0.20)' : 'rgba(217,255,87,0.16)';
    pickerCtx.fillRect(x,y,w,h);
    pickerCtx.strokeStyle = finalized ? '#3EF5C1' : '#D9FF57';
    pickerCtx.lineWidth = Math.max(3, pickerCanvas.width/220);
    pickerCtx.strokeRect(x,y,w,h);
}
get('source').onchange = () => chooseSource(false);
get('clearSubject').onclick = clearTarget;
get('drawSubject').onclick = () => {
    if ((!stillFrames && (!sourceVideo.videoWidth || sourceVideo.readyState < 2)) ||
        (stillFrames && !get('sourceStill').naturalWidth)) {
        get('subjectPickStatus').textContent = 'Wait for the video or extracted frame to load, then try again.';
        return;
    }
    sourceVideo.pause();
    sourceVideo.controls = false;
    if (!stillFrames) {
        pickerCanvas.width = sourceVideo.videoWidth;
        pickerCanvas.height = sourceVideo.videoHeight;
    } else {
        pickerCanvas.width = get('sourceStill').naturalWidth;
        pickerCanvas.height = get('sourceStill').naturalHeight;
    }
    pickerCanvas.hidden = false;
    pickerCanvas.style.pointerEvents = 'auto';
    drawingSubject = true;
    selectedSubject = null;
    get('verifySubject').disabled = true;
    clearMaskPreview();
    paintBox(null);
    get('drawSubject').textContent = 'Drag on the video to select';
    get('subjectPickStatus').textContent = 'Drag from the top-left to bottom-right of the intended subject, including their entire body.';
};
pickerCanvas.addEventListener('pointerdown', event => {
    if (!drawingSubject) return;
    event.preventDefault();
    dragOrigin = canvasPoint(event);
    dragCurrent = dragOrigin;
    pickerCanvas.setPointerCapture(event.pointerId);
});
pickerCanvas.addEventListener('pointermove', event => {
    if (!drawingSubject || !dragOrigin) return;
    dragCurrent = canvasPoint(event);
    paintBox(boxBetween(dragOrigin,dragCurrent));
});
pickerCanvas.addEventListener('pointerup', event => {
    if (!drawingSubject || !dragOrigin) return;
    event.preventDefault();
    const box = boxBetween(dragOrigin,canvasPoint(event));
    dragOrigin = dragCurrent = null;
    if (box.x1-box.x0 < boxMin || box.y1-box.y0 < boxMin) {
        get('subjectPickStatus').textContent = 'The box is too small. Draw a rectangle around the whole person.';
        paintBox(null);
        return;
    }
    selectedSubject = {
        x: (box.x0+box.x1)/2, y: (box.y0+box.y1)/2,
        time: currentPickerTime(), box
    };
    drawingSubject = false;
    pickerCanvas.style.pointerEvents = 'none';
    sourceVideo.controls = !stillFrames;
    get('drawSubject').textContent = 'Redraw selection box';
    get('verifySubject').disabled = false;
    get('subjectPickStatus').textContent = `Box selected at ${currentPickerTime().toFixed(2)}s. Choose “Preview selected subject” to check it before rendering.`;
    paintBox(box, true);
});
sourceVideo.addEventListener('play', () => { if (!drawingSubject) pickerCanvas.hidden = true; });
sourceVideo.addEventListener('seeked', () => { if (!drawingSubject && selectedSubject) pickerCanvas.hidden = Math.abs(sourceVideo.currentTime-selectedSubject.time)>0.04; });
sourceVideo.addEventListener('pause', () => { if (!drawingSubject && selectedSubject && Math.abs(sourceVideo.currentTime-selectedSubject.time)<0.04) pickerCanvas.hidden = false; });

function showExtractedFrame(index) {
    stillFrameIndex = index;
    clearTarget();
    const item=stillFrames[index];
    get('sourceStill').src = item.image;
    get('sourceStill').hidden = false;
    sourceVideo.pause();
    sourceVideo.hidden = true;
    get('sourceFrameChoices').querySelectorAll('button').forEach((button,i) => {
        button.classList.toggle('selected',i===index);
    });
    get('subjectPickStatus').textContent = `Extracted frame at ${item.time.toFixed(2)}s. Click “Draw selection box” and drag over your subject.`;
}
get('loadFrames').onclick = async () => {
    const file=get('source').files[0];
    const form=new FormData();
    if (!sample && file) form.set('file',file);
    get('loadFrames').disabled=true;
    get('subjectPickStatus').textContent='Extracting still frames on the server…';
    try {
        const response=await fetch(sample ? '/api/demo-target-frames' : '/api/target-frames',
                                   {method:'POST',body:form});
        const data=await response.json();
        if (!response.ok) throw new Error(data.detail || 'Could not extract frames.');
        stillFrames=data.frames;
        const choices=get('sourceFrameChoices');
        choices.replaceChildren();
        stillFrames.forEach((item,i) => {
            const button=document.createElement('button');
            button.type='button';
            const image=document.createElement('img');
            image.src=item.image;
            image.alt=`Frame ${i+1}`;
            const label=document.createElement('span');
            label.textContent=`${item.time.toFixed(1)}s`;
            button.append(image,label);
            button.onclick=()=>showExtractedFrame(i);
            choices.append(button);
        });
        choices.hidden=false;
        showExtractedFrame(Math.floor(stillFrames.length/2));
    } catch (error) {
        get('subjectPickStatus').textContent=error.message;
    } finally {
        get('loadFrames').disabled=false;
    }
};
get('verifySubject').onclick = async () => {
    if (!selectedSubject) return;
    const file = get('source').files[0];
    const form = new FormData();
    if (!sample && file) form.set('file',file);
    form.set('threshold',get('threshold').value);
    for (const [name,value] of Object.entries({
        target_x:selectedSubject.x, target_y:selectedSubject.y, target_time:selectedSubject.time,
        target_box_x0:selectedSubject.box.x0,target_box_y0:selectedSubject.box.y0,
        target_box_x1:selectedSubject.box.x1,target_box_y1:selectedSubject.box.y1
    })) form.set(name, String(value));
    get('verifySubject').disabled = true;
    get('subjectPickStatus').textContent = 'Checking the target region in the original footage…';
    try {
        const response = await fetch(sample ? '/api/demo-target-preview' : '/api/target-preview', {method:'POST',body:form});
        if (!response.ok) {
            const data = await response.json();
            throw new Error(data.detail || 'Could not preview this subject.');
        }
        clearMaskPreview();
        maskPreviewUrl = URL.createObjectURL(await response.blob());
        get('subjectMaskPreview').src = maskPreviewUrl;
        get('subjectMaskPreview').hidden = false;
        get('subjectPickStatus').textContent = response.headers.get('X-Target-Detected') === 'yes'
            ? 'Green overlay shows the selected detected subject. Check it is the RIGHT person before rendering.'
            : 'No reliable motion mask at this instant. The box is saved, but choose a more active frame or use SAM for more reliable tracking.';
    } catch (error) {
        get('subjectPickStatus').textContent = error.message;
    } finally {
        get('verifySubject').disabled = false;
    }
};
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
    if (selectedSubject) {
        form.set('target_x', selectedSubject.x.toString());
        form.set('target_y', selectedSubject.y.toString());
        form.set('target_time', selectedSubject.time.toString());
        for (const [name, value] of Object.entries({target_box_x0:selectedSubject.box.x0, target_box_y0:selectedSubject.box.y0, target_box_x1:selectedSubject.box.x1, target_box_y1:selectedSubject.box.y1})) form.set(name, String(value));
    }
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
        const activation = data.outputs.activation;
        const fast = data.outputs.superspeed;
        get('preview').src = base + activation.video;
        get('superspeedPreview').src = base + fast.video;
        get('download').href = base + activation.video;
        get('downloadSuperspeed').href = base + fast.video;
        for (const id of ['download', 'downloadSuperspeed', 'inspectHere', 'inspectSuperspeed']) {
            get(id).hidden = false;
        }
        openInspection(activation, base, get('preview'));
        openVideoFlow(activation, base + activation.inspection.video, latestSourceName);
        get('status').textContent = 'Both videos are ready: Activation (' + activation.duration.toFixed(1)
            + ' seconds, ' + activation.peak_visible_afterimages + ' peak afterimages) and Superspeed ('
            + fast.duration.toFixed(1) + ' seconds, normal speed and original colors).'
            + (activation.sam_resolution ? ' SAM used at ' + activation.sam_resolution + 'px.' : ' Standard extraction used.');
        if (previous) fetch('/api/results/' + previous, {method:'DELETE'}).catch(() => {});
    } catch (error) {
        get('status').textContent = error.message;
    } finally {
        get('inputs').disabled = false;
    }
};
