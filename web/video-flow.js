'use strict';

const openVideoFlow = (() => {
    const media = document.getElementById('flowMedia');
    const source = document.getElementById('flowSource');
    const status = document.getElementById('flowStatus');
    const frames = document.getElementById('flowFrames');
    const slider = document.getElementById('flowSlider');
    const time = document.getElementById('flowTime');
    const sourceMethod = document.getElementById('flowSourceMethod');
    const sourceDetails = document.getElementById('flowSourceDetails');
    const cutoutMethod = document.getElementById('flowCutoutMethod');
    const cutoutDetails = document.getElementById('flowCutoutDetails');
    const cutoutFrame = document.getElementById('flowCutoutFrame');
    const samSource = document.getElementById('flowSamSource');
    const canvases = Array.from(frames.querySelectorAll('canvas'));
    const contexts = canvases.map(canvas => canvas.getContext('2d'));

    return (result, inspectionUrl, sourceName) => {
        const previous = media.firstElementChild;
        const video = document.createElement('video');
        video.preload = 'auto';
        video.muted = true;
        video.playsInline = true;
        media.replaceChildren(video);
        if (previous) {
            previous.removeAttribute('src');
            previous.load();
        }

        const {fps, frames: frameCount, inspection} = result;
        const [width, height] = inspection.tile_size;
        let requested = Math.floor(frameCount / 2);
        let mostEchoes = 0;
        inspection.frames.forEach((frame, index) => {
            if (frame.echoes.length > mostEchoes) {
                mostEchoes = frame.echoes.length;
                requested = index;
            }
        });
        let inFlight = null;
        let displayed = null;
        const isCurrent = () => media.firstElementChild === video;
        const frameLabel = index => `${(index / fps).toFixed(2)} s · ${index + 1} / ${frameCount}`;

        frames.hidden = true;
        source.textContent = sourceName;
        source.hidden = false;
        sourceMethod.textContent = result.selected_subject ? 'Independent timelines' : result.activation_window ? 'FFmpeg interpolation' : 'OpenCV decoding';
        sourceDetails.textContent = result.selected_subject
            ? 'OpenCV decodes source frames. The primary subject and surrounding world use separate source-time positions during activation. The ending returns to intact original frames.'
            : result.activation_window
            ? 'FFmpeg blends neighboring source frames to create intermediate frames for the half-speed section (or uses the interpolation mode configured on the server). OpenCV then reads the retimed frames for processing.'
            : 'OpenCV decodes the video and samples frames at the output frame rate, capped at 30 fps. Wide clips are resized to a working width of 640 pixels.';

        samSource.hidden = !result.sam_resolution;
        if (result.sam_resolution) {
            cutoutMethod.textContent = 'SAM 2.1 Tiny';
            cutoutDetails.textContent = 'SAM stands for Segment Anything Model. Meta’s model takes a prompt and predicts which pixels belong to the same object. The selected points prompt SAM, which propagates masks across later frames. This render uses ' +
                result.sam_resolution + ' × ' + result.sam_resolution + ' pixels internally.';
        } else if (result.person_matte_frames > 0) {
            cutoutMethod.textContent = 'MediaPipe Pose and GrabCut';
            cutoutDetails.textContent = 'MediaPipe Pose estimates body landmarks and a person mask. GrabCut refines uncertain mask edges using foreground and background colors. The renderer can also use the motion mask when a person mask is unavailable and the mode allows it.';
        } else {
            cutoutMethod.textContent = 'Motion mask and GrabCut';
            cutoutDetails.textContent = 'The motion mask marks likely subject pixels. OpenCV’s GrabCut uses those pixels as a starting point, then compares foreground and background colors to refine uncertain edges when there is enough evidence.';
        }

        document.getElementById('renderFlow').hidden = false;
        status.hidden = false;
        status.textContent = 'Loading processing stages…';
        slider.max = frameCount - 1;
        slider.value = requested;
        slider.setAttribute('aria-valuetext', frameLabel(requested));
        for (const canvas of canvases) {
            canvas.width = width;
            canvas.height = height;
        }

        function draw(index) {
            contexts.forEach((ctx, tile) => {
                const x = (tile % 3) * width;
                const y = Math.floor(tile / 3) * height;
                ctx.drawImage(video, x, y, width, height, 0, 0, width, height);
            });
            displayed = index;
            time.value = frameLabel(index);
            cutoutFrame.textContent = inspection.frames[index].mask;
            frames.hidden = false;
            status.hidden = true;
        }

        function seekLatest() {
            if (!isCurrent() || inFlight !== null || displayed === requested
                || video.readyState < HTMLMediaElement.HAVE_METADATA) return;
            // Seek inside the frame interval to avoid landing on the previous frame.
            const position = (requested + 0.25) / fps;
            if (video.currentTime === position) {
                if (video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) draw(requested);
                return;
            }
            inFlight = requested;
            video.currentTime = position;
        }

        slider.oninput = () => {
            requested = slider.valueAsNumber;
            slider.setAttribute('aria-valuetext', frameLabel(requested));
            seekLatest();
        };
        video.addEventListener('loadedmetadata', seekLatest);
        video.addEventListener('loadeddata', seekLatest);
        video.addEventListener('seeked', () => {
            if (!isCurrent()) return;
            const index = inFlight;
            inFlight = null;
            if (index === requested && video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
                draw(index);
            } else {
                seekLatest();
            }
        });
        video.addEventListener('error', () => {
            if (!isCurrent()) return;
            frames.hidden = true;
            status.hidden = false;
            status.textContent = 'Could not load the processing stages for this render.';
        });
        video.src = inspectionUrl;
    };
})();
