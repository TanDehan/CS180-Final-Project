'use strict';
// UI for prompted SAM subject tracking. Preview is served by the Python API.
(() => {
    const el = id => document.getElementById(id);
    const video = el('selectionSource');
    const canvas = el('selectionCanvas');
    const ctx = canvas.getContext('2d');
    const scrub = el('selectionTime');
    const status = el('selectionStatus');
    let objectUrl = null;
    let points = [];
    let pointMode = 1;
    let loaded = false;
    let maskOverlay = null;
    let previewSerial = 0;
    window.selectedSubjectPoints = () => points.map(p => ({...p}));
    window.selectedSubjectTime = () => video.currentTime || 0;
    const showing = () => !el('subjectPicker').hidden;
    const notifySelection = () => {
        el('clearSecondary').disabled = !points.some(p => p.label === 0);
        el('markOpponent').disabled = !points.some(p => p.label === 1);
        el('previewSelection').disabled = !points.some(p => p.label === 1);
        document.dispatchEvent(new Event('subject-selection-change'));
    };

    function clearOverlay() {
        previewSerial++;
        if (maskOverlay && typeof maskOverlay.close === 'function') maskOverlay.close();
        maskOverlay = null;
    }
    function setPointMode(mode) {
        pointMode = mode;
        el('markActor').setAttribute('aria-pressed', String(mode === 1));
        el('markOpponent').setAttribute('aria-pressed', String(mode === 0));
    }
    function draw() {
        if (!loaded || !showing() || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) return;
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(maskOverlay || video, 0, 0, canvas.width, canvas.height);
        const dot = Math.max(5, Math.round(canvas.width / 110));
        ctx.font = `bold ${Math.max(11, Math.round(dot * 1.9))}px sans-serif`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        for (const p of points) {
            const x = p.x * canvas.width;
            const y = p.y * canvas.height;
            ctx.beginPath();
            ctx.arc(x, y, dot, 0, Math.PI * 2);
            ctx.fillStyle = p.label ? '#40edff' : '#ff5656';
            ctx.fill();
            ctx.strokeStyle = '#111';
            ctx.lineWidth = 2;
            ctx.stroke();
            ctx.fillStyle = '#101a1c';
            ctx.fillText(p.label ? '+' : '−', x, y);
        }
    }
    function clearSelection(message) {
        points = [];
        setPointMode(1);
        clearOverlay();
        status.textContent = message || 'Click the primary subject to receive the blue trail.';
        draw();
        notifySelection();
    }
    window.loadSelectionSource = (file, useSample) => {
        if (objectUrl) URL.revokeObjectURL(objectUrl);
        objectUrl = file ? URL.createObjectURL(file) : null;
        loaded = false;
        el('subjectPicker').hidden = !file && !useSample;
        clearSelection();
        if (file || useSample) video.src = objectUrl || '/assets/demo_runner.mp4';
        else { video.removeAttribute('src'); video.load(); }
    };
    video.addEventListener('loadedmetadata', () => {
        loaded = true;
        const scale = Math.min(1, 640 / Math.max(video.videoWidth, video.videoHeight));
        canvas.width = Math.max(2, Math.round(video.videoWidth * scale));
        canvas.height = Math.max(2, Math.round(video.videoHeight * scale));
        scrub.max = Math.max(0, video.duration - .05);
        scrub.value = '0';
        video.currentTime = 0;
        el('selectionTimeLabel').textContent = '0.00 s';
        draw();
    });
    video.addEventListener('loadeddata', draw);
    video.addEventListener('error', () => {
        loaded = false;
        clearSelection('Could not load the source video. Try an MP4.');
    });
    video.addEventListener('seeked', () => {
        el('selectionTimeLabel').textContent = `${video.currentTime.toFixed(2)} s`;
        draw();
    });
    scrub.addEventListener('input', () => {
        // Point coordinates refer to ONE displayed frame; don't silently carry them to another.
        clearSelection('Frame changed. Click the primary subject on this frame.');
        video.currentTime = Number(scrub.value);
    });

    function addPoint(event, label) {
        if (!loaded || !showing() || el('inputs').disabled || video.seeking || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) return;
        const rect = canvas.getBoundingClientRect();
        const x = (event.clientX - rect.left) / rect.width;
        const y = (event.clientY - rect.top) / rect.height;
        if (!Number.isFinite(x) || !Number.isFinite(y) || x < 0 || x > 1 || y < 0 || y > 1) return;
        clearOverlay();
        if (label === 0 && !points.some(p => p.label === 1)) {
            status.textContent = 'First click the primary subject, then mark the optional secondary subject.';
            return;
        }
        if (points.length >= 16) {
            status.textContent = 'Up to 16 points are supported. Clear the selection to start over.';
            return;
        }
        points.push({x, y, label});
        const inc = points.filter(p => p.label === 1).length;
        const exc = points.length - inc;
        status.textContent = exc
            ? `Selected: ${inc} primary point(s), ${exc} secondary point(s). Preview the SAM mask to verify both.`
            : `Primary selected (${inc} point(s)). Ready to generate or preview masks.`;
        draw();
        notifySelection();
    }
    el('markActor').addEventListener('click', () => setPointMode(1));
    el('markOpponent').addEventListener('click', () => setPointMode(0));
    canvas.addEventListener('click', event => {
        // Right-click/Alt-click remain quick ways to mark the secondary subject.
        addPoint(event, event.altKey ? 0 : pointMode);
    });
    canvas.addEventListener('contextmenu', event => {
        event.preventDefault();
        addPoint(event, 0);
    });
    el('clearSelection').addEventListener('click', () => clearSelection());
    el('clearSecondary').addEventListener('click', () => {
        points = points.filter(p => p.label === 1);
        clearOverlay();
        setPointMode(1);
        status.textContent = 'Secondary cleared. Primary selection is ready.';
        draw();
        notifySelection();
    });
    el('previewSelection').addEventListener('click', async () => {
        if (!points.some(p => p.label === 1)) {
            status.textContent = 'Click the primary subject first (cyan +).';
            return;
        }
        const serial = ++previewSerial;
        const button = el('previewSelection');
        button.disabled = true;
        status.textContent = 'Running SAM mask preview for the selected frame…';
        const form = new FormData();
        if (el('source').files[0]) form.set('file', el('source').files[0]);
        else form.set('use_demo', 'true');
        form.set('subject_points', JSON.stringify(points));
        form.set('selection_time', video.currentTime);
        form.set('extraction_model', el('extractionModel').value);
        try {
            const response = await fetch('/api/subject-preview', {method: 'POST', body: form});
            if (serial !== previewSerial) return;
            if (response.status === 404) {
                throw Error('SAM preview endpoint is missing (HTTP 404). Stop the local server, copy the updated server.py, restart python run.py, then reload this page.');
            }
            if (!response.ok) {
                let detail;
                try { detail = (await response.json()).detail; } catch (_) {}
                throw Error(detail || `SAM preview failed (HTTP ${response.status}).`);
            }
            if (!(response.headers.get('content-type') || '').includes('image/png')) {
                throw Error('The server did not return a PNG mask. Check that the new backend is running.');
            }
            const bitmap = await createImageBitmap(await response.blob());
            if (serial !== previewSerial) {bitmap.close(); return;}
            clearOverlay();
            maskOverlay = bitmap;
            status.textContent = points.some(p => p.label === 0)
                ? 'SAM preview shown. Cyan = primary subject, red = protected secondary subject. Refine the clicks before rendering.'
                : 'Primary mask preview shown. Ready to generate if the mask looks correct.';
            draw();
        } catch (error) {
            if (serial === previewSerial) status.textContent = error.message;
        } finally {
            button.disabled = !points.some(p => p.label === 1);
        }
    });
    notifySelection();
})();
