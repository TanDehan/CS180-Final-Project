'use strict';
const openInspection = (() => {
    const el = id => document.getElementById(id);
    const video = el('stageVideo');
    const steps = [
        ['Source', 'The source frame used for the primary subject at this point in playback.'],
        ['Background', 'The estimated background aligned to this frame. Black areas can indicate missing coverage or failed alignment.'],
        ['Motion mask', 'Strong changes seed the motion mask. Connected weaker changes can recover limbs. Check for missing feet, shadows, or pavement here.'],
        ['Subject cutout', 'The cutout eligible for capture on this frame. The composite can still protect the live subject using neighboring frames when capture is withheld.'],
        ['Afterimages / streak', 'Activation shows persistent textured pose copies; superspeed shows one diffuse, original-color streak. The live subject is restored over the effect.'],
        ['Composite', 'The final frame after adding the trails and restoring the current subject.'],
        ['Person probability', 'Person-model output before clipping to the joints, for the accepted detection. Black when no detection was accepted.'],
        ['Live protection', 'The exact mask used before export. White restores source pixels fully, gray partially, and black leaves the effect visible.'],
        ['Protection overlay', 'Green shows live protection on the source frame. Inspect the raised limb and the background just outside its outline.']
    ];
    let data, selected = 0, index = 0, pending = null;
    let sourceVideo = el('preview');
    const buttons = steps.map(([label], i) => {
        const b = document.createElement('button');
        b.type = 'button'; b.textContent = (i+1) + '. ' + label;
        b.onclick = () => select(i);
        el('stageButtons').append(b);
        return b;
    });
    const view = el('inspectView');
    const crop = el('stageCrop');
    function zoomOrigin(x,y) {
        crop.style.transformOrigin = (100*x)+'% '+(100*y)+'%';
    }
    el('inspectZoom').onchange = event => {
        crop.style.transform = 'scale('+event.target.value+')';
    };
    view.addEventListener('pointerdown', event => {
        const box = view.getBoundingClientRect();
        zoomOrigin((event.clientX-box.left)/box.width,(event.clientY-box.top)/box.height);
    });
    function select(i) {
        selected = i;
        buttons.forEach((b,j) => b.setAttribute('aria-pressed', String(i === j)));
        video.style.transform = 'translate(' + (-(i%3)*100/3) + '%, ' + (-Math.floor(i/3)*100/3) + '%)';
        el('stageExplanation').textContent = i === 6 && data.sam_resolution
            ? 'The mask predicted by SAM 2.1 Tiny. Black indicates no tracked cutout on this frame.'
            : i === 8 && data.selected_subject
                ? `Green = live primary subject (${data.actor_speed ?? 1}×); red = secondary subject at slowed WORLD time (${data.world_speed_applied ?? 'unknown'}×); yellow = both; magenta = source-time overlap region where ghosts are suppressed. If red fails to cover the secondary subject, tracking or alignment needs attention.`
                : steps[i][1];
        details();
    }
    function details() {
        if (!data) return;
        const frame = data.inspection.frames[index];
        el('frameSlider').value = index;
        el('frameLabel').value = (index/data.fps).toFixed(2) + ' s · ' + (index+1) + '/' + data.frames;
        el('frameInfo').textContent = frame.mask + ' · ' + (data.activation_window ? ((frame.saved ? 'New pose stored' : 'No new pose stored') + ' · Visible afterimages: ' + frame.echoes.length) : ('Diffuse streak · contraction: ' + Math.round(100*(frame.streak_contraction || 0)) + '%')); 
        const links = el('poseLinks');
        links.replaceChildren();
        if (selected === 4 && frame.echoes.length) {
            links.append('Inspect pose from');
            for (const sourceFrame of frame.echoes) {
                const b = document.createElement('button');
                b.type = 'button';
                b.textContent = (sourceFrame/data.fps).toFixed(2) + ' s';
                b.onclick = () => { seek(sourceFrame); select(3); };
                links.append(b);
            }
        }
    }
    function at(time) { return Math.max(0, Math.min(data.frames-1, Math.floor(time*data.fps + 0.0001))); }
    function seek(i) {
        if (!data) return;
        video.pause();
        index = Math.max(0, Math.min(data.frames-1, i));
        pending = index;
        if (video.readyState >= 1) video.currentTime = (index + 0.25)/data.fps;
        details();
    }
    video.onloadedmetadata = () => seek(pending ?? 0);
    video.onseeked = () => { pending = null; if (data) {index=at(video.currentTime); details();} };
    function track(time) {
        if (!data || pending !== null || video.paused) return;
        const next = at(time);
        if (index !== next) { index = next; details(); }
    }
    if ('requestVideoFrameCallback' in video) {
        const update = (_, meta) => { track(meta.mediaTime); video.requestVideoFrameCallback(update); };
        video.requestVideoFrameCallback(update);
    } else video.ontimeupdate = () => track(video.currentTime);
    el('stagePlay').onclick = () => {
        if (video.paused) {sourceVideo.pause(); video.play().catch(() => {});}
        else video.pause();
    };
    video.onplay = () => {el('stagePlay').textContent='Pause';};
    video.onpause = () => {el('stagePlay').textContent='Play';};
    el('frameSlider').oninput = e => seek(Number(e.target.value));
    el('frameBack').onclick = () => seek(index-1);
    el('frameNext').onclick = () => seek(index+1);
    el('preview').addEventListener('play', () => video.pause());
    return (result, base, source, jumpToFrame = false) => {
        sourceVideo = source || el('preview');
        video.pause();
        data = result; index = 0; pending = 0;
        buttons[6].textContent = data.sam_resolution ? '7. SAM mask' : '7. Person probability';
        const [w,h] = data.inspection.tile_size;
        el('inspectView').style.aspectRatio = w + '/' + h;
        el('inspectScreen').style.setProperty('--aspect', w/h);
        el('frameSlider').max = data.frames-1;
        video.src = base + data.inspection.video;
        el('inspector').hidden = false;
        el('inspector').open = jumpToFrame;
        select(jumpToFrame ? 5 : 0);
        if (jumpToFrame) {
            sourceVideo.pause();
            seek(at(sourceVideo.currentTime));
            el('inspector').scrollIntoView({block:'start'});
        }
    };
})();
