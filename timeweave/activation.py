"""Choose the visual activation window without changing video playback speed."""


def activation_window(fps: float, duration: float) -> tuple[float, float]:
    """Return frame-aligned start/end times for the green grade and afterimages.

    The original source frames and audio are used directly. Nothing is
    interpolated, duplicated, dropped for slow motion, or time-stretched.
    """
    frames = max(3, round(duration * fps))
    start = max(1, round(frames * 0.15)) / fps
    end = min(frames - 1, round(frames * 0.85)) / fps
    return start, end
