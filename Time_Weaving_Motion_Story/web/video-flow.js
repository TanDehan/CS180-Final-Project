'use strict';

const openVideoFlow = (() => {
    const media = document.getElementById('flowMedia');
    const source = document.getElementById('flowSource');
    const status = document.getElementById('flowStatus');
    const frames = document.getElementById('flowFrames');
    const slider = document.getElementById('flowSlider');
    const time = document.getElementById('flowTime');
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
