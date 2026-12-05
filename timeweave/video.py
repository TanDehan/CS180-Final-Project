"""Render delayed foreground cutouts over a moving source clip."""
from .continuity import FramePair, PendingFrame
from .inspection import StageRecorder
from .echo import EchoTrail
from .effects import ACTIVATION_ZOOM, FixedZoom, SpeedStreak, lime_mint_grade
from .matting import MatteMemory, refine_cutout
from .person import PersonMatte, connected_live_alpha
from .sam import SAM_RESOLUTIONS, SamTracker
from pathlib import Path
import math
import subprocess
from tempfile import TemporaryDirectory

import cv2
import imageio_ffmpeg
import numpy as np

from .core import load_frames
from .activation import activation_window
from .motion import CameraPath, camera_step, scene_discontinuity, subject_mask
from .target import TargetPath


GREEN_HUE = 120
BLUE_HUE = 240
MAX_SECONDS = 25


def trail_color(gray, progress):
    hue = GREEN_HUE + (BLUE_HUE - GREEN_HUE) * progress
    hsv = np.array([[[hue, 220 / 255, 1]]], dtype=np.float32)
    tint = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    brightness = cv2.addWeighted(gray, 0.83, gray, 0, 57)
    return brightness[:, :, None] * tint


def paint_ghost(result, warped_gray, mask, progress, strength):
    x, y, w, h = cv2.boundingRect(mask)
    if w == 0 or strength <= 0:
        return
    region = np.s_[y:y+h, x:x+w]
    patch = result[region]
    alpha = mask[region].astype(np.float32) / 255
    if warped_gray.ndim == 3:
        # Store and replay original RGB textures, not a flat monochrome mask.
        # Keep shading, shirt color and individual limb positions recognizable.
        original = warped_gray[region].astype(np.float32)
        gray = cv2.cvtColor(warped_gray[region], cv2.COLOR_BGR2GRAY)
        tinted = trail_color(gray, progress)
        color = np.clip(0.46 * original + 0.54 * tinted, 0, 255)
    else:
        color = trail_color(warped_gray[region], progress)
    patch += (alpha * strength)[:,:,None] * (color - patch)


def paint_textured_pose(canvas, original, warp, exposed, progress, strength):
    """Warp just the exposed pose region, preserving the captured color texture."""
    x, y, w, h = cv2.boundingRect(exposed)
    if not w or not h or strength <= 0:
        return
    local = warp.astype(np.float32).copy()
    local[:, 2] -= np.array([x, y], np.float32)
    source = cv2.warpAffine(original, local, (w, h))
    region = np.s_[y:y+h, x:x+w]
    alpha = exposed[region].astype(np.float32) / 255
    luma = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    color = 0.46 * source.astype(np.float32) + 0.54 * trail_color(luma, progress)
    target = canvas[region]
    target += (alpha * strength)[:,:,None] * (color - target)


def decoded_frames(cap, fps, limit, size):
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(source_fps) or source_fps < 1 or source_fps > 240:
        source_fps = 24
    frame_number = sampled = 0
    while frame_number / source_fps < limit:
        ok, frame = cap.read()
        if not ok:
            break
        t = frame_number / source_fps
        frame_number += 1
        if t + 1e-8 >= sampled / fps:
            yield t, cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            sampled += 1


def video_duration(source, info):
    fps = info["fps"]
    count = info["original_frame_count"]
    if count <= 0:
        cap = cv2.VideoCapture(str(source))
        try:
            count = 0
            while count / fps < MAX_SECONDS and cap.grab():
                count += 1
        finally:
            cap.release()
    return min(count / fps, MAX_SECONDS)


def sam_seed(path, times, threshold, person, time, frame, target=None):
    index = int(np.abs(times - time).argmin())
    step = camera_step(path.frames[index], frame)
    if step is None:
        return None
    reference, coverage = path.background(index)
    size = (frame.shape[1], frame.shape[0])
    background = cv2.warpAffine(reference, step[:2], size)
    valid = cv2.warpAffine(coverage, step[:2], size, flags=cv2.INTER_NEAREST)
    target_center = None
    if target is not None:
        anchor_center = target.center_for_anchor(index)
        if anchor_center is None:
            return None
        target_center = (step @ [*anchor_center, 1])[:2]
        if target.user_box:
            # With a user-drawn rectangle, SAM must be prompted with THAT
            # person, even if they were not moving on this particular frame.
            from .target import project_box
            box=project_box(target.box_for_anchor(index),step)
            x0,y0,x1,y1=np.round(box).astype(int)
            x0,y0=max(0,x0),max(0,y0)
            x1,y1=min(frame.shape[1],x1),min(frame.shape[0],y1)
            prompt=np.zeros(frame.shape[:2],np.uint8)
            if x1>x0 and y1>y0:
                prompt[y0:y1,x0:x1]=255
                return prompt
            return None
    mask, center = subject_mask(frame, background, valid, threshold,
                                select_center=target_center, strict=target is not None)
    if center is None:
        return None
    if person is None:
        return mask
    verified, confirmed = person.refine(frame, mask, background, target_center=target_center)
    return verified if confirmed and verified.any() else None


def _render_frames(source, path, times, fps, count, threshold, silent_file, window, limit, last_color_frame, stages, people_only, sam, expected_duration=None, target=None):
    height, width = path.frames[0].shape[:2]
    # H.264 with 4:2:0 chroma requires even dimensions. Pad inside FFmpeg.
    padding = "pad=ceil(iw/2)*2:ceil(ih/2)*2"
    writer = imageio_ffmpeg.write_frames(
        str(silent_file), (width, height), fps=fps, pix_fmt_in="bgr24",
        codec="libx264", macro_block_size=1,
        output_params=["-vf", padding, "-preset", "veryfast"],
    )
    activation = window is not None
    # Retain every deliberately sampled distinct pose until the activation ends.
    # Capture density adapts to active duration, keeping CPU usage bounded.
    span = (window[1]-window[0]) if activation else 0
    trail = EchoTrail(count, persistent=True,
                     min_interval=span / max(8, min(24, 2*count))) if activation else None
    streak = SpeedStreak() if not activation else None
    fixed_zoom = FixedZoom(width, height, ACTIVATION_ZOOM).matrix() if activation else None
    matte = PersonMatte() if sam is None or people_only else None
    memory = MatteMemory()
    if people_only and matte.model is None:
        raise ValueError("Person-only trails need MediaPipe from requirements.txt installed in the Python environment running the app.")
    refined = sam_frames = peak_echoes = 0
    person_shots = set()
    if sam is None and matte.model is not None and not people_only and target is None:
        # Look ahead so partial entrants and cars do not seed the trail before
        # the first confident person detection in a shot.
        for i in np.unique(np.linspace(0,len(path.frames)-1,min(9,len(path.frames))).astype(int)):
            if path.shots[i] in person_shots:
                continue
            bg, coverage = path.background(i)
            seed, _ = subject_mask(path.frames[i], bg, coverage, threshold)
            _, confirmed = matte.refine(path.frames[i], seed)
            if confirmed:
                person_shots.add(path.shots[i])
    person_locked = False
    anchor = shot = -1
    center_world = None
    pending = None
    previous_frame = None
    previous_pose = basis = np.eye(3)
    reanchor = False
    missed = 0
    stored_poses = {}
    first_color_frame = 0
    cap = cv2.VideoCapture(str(source))
    frames = decoded_frames(cap, fps, limit, (width, height))
    if sam is None:
        tracked = ((t, frame, None) for t, frame in frames)
    else:
        def seed_at(time, frame):
            return sam_seed(path, times, threshold, matte, time, frame, target)
        tracked = sam.track(frames, seed_at)
    written = detected = 0
    try:
        writer.send(None)
        stages.writer.send(None)
        for t, frame, sam_mask in tracked:
            index = int(np.abs(times - t).argmin())
            if index != anchor:
                anchor = index
                reference, coverage = path.background(anchor)
            new_segment = path.shots[anchor] != shot
            anchor_subject = None
            if memory.alpha is not None and not (new_segment or reanchor):
                to_anchor = path.poses[anchor] @ basis @ np.linalg.inv(previous_pose)
                anchor_subject = cv2.warpAffine(memory.alpha, to_anchor[:2], (width, height))
            step = camera_step(path.frames[anchor], frame, anchor_subject)
            bridge = None
            if previous_frame is not None and (new_segment or step is None or reanchor):
                bridge = camera_step(previous_frame, frame, memory.alpha)
            cut = (previous_frame is not None and bridge is None
                   and (new_segment or step is None or reanchor)
                   and scene_discontinuity(previous_frame, frame))
            if cut or previous_frame is None:
                if trail is not None:
                    trail.clear()
                if streak is not None:
                    streak.clear()
                memory.reset()
                center_world = None
                previous_pose = basis = np.eye(3)
                reanchor = False
                person_locked = people_only or path.shots[anchor] in person_shots
            shot = path.shots[anchor]
            pose = previous_pose if bridge is None else bridge @ previous_pose
            if step is None:
                reanchor = True
            else:
                local_pose = step @ path.poses[anchor]
                if new_segment or reanchor or cut:
                    basis = np.linalg.solve(local_pose, pose)
                pose = local_pose @ basis
                reanchor = False
            previous_pose, previous_frame = pose, frame
            # Extract the live subject BEFORE grading: the background turns lime,
            # but the moving person always retains the original source colors.
            power = 1.0
            if activation:
                start, end = window
                ramp = min(0.30, (end-start)/4)
                power = float(np.clip(min(t-start, end-t)/max(ramp,0.01), 0, 1))
                power = power**2 * (3-2*power)
            empty = np.zeros((height, width), np.uint8)
            aligned_bg = np.zeros_like(frame)
            motion_mask = empty
            ghost_view = np.zeros_like(frame, dtype=np.float32)
            visible = []
            extraction = "Camera alignment unavailable"
            saved = False
            size = (width, height)
            alpha = empty
            raw = None
            used_person = False
            prior = memory.predict(frame)
            if step is None:
                if prior is not None:
                    alpha = np.uint8(prior * 0.7)
                memory.update(alpha, False)
                extraction = "Alignment uncertain · retaining earlier poses"
            else:
                bg = cv2.warpAffine(reference, step[:2], size)
                valid = cv2.warpAffine(coverage, step[:2], size, flags=cv2.INTER_NEAREST)
                predicted = None if center_world is None else (pose @ center_world)[:2]
                target_center = None
                if target is not None:
                    anchor_center = target.center_for_anchor(anchor)
                    if anchor_center is not None:
                        target_center = (step @ [*anchor_center, 1])[:2]
                    # Only use a center from the live tracker if it remains
                    # consistent with the manually selected person's path.
                    if target_center is None:
                        predicted = None
                    elif predicted is not None and np.linalg.norm(predicted-target_center) < 0.07*np.hypot(width,height):
                        target_center = 0.65*predicted + 0.35*target_center
                target_box = None
                if target is not None:
                    anchor_box = target.box_for_anchor(anchor)
                    if anchor_box is not None:
                        from .target import project_box
                        target_box = project_box(anchor_box, step)
                        # Permit ordinary limb motion around the selected box,
                        # but do not expand to the whole scene or other people.
                        dimensions=target_box[2:]-target_box[:2]
                        margin=np.maximum(6,dimensions*.16)
                        target_box = target_box + [-margin[0],-margin[1],margin[0],margin[1]]
                mask, center = subject_mask(frame, bg, valid, threshold, predicted if target is None else None,
                                            select_center=target_center, select_box=target_box,
                                            strict=target is not None)
                aligned_bg = cv2.bitwise_and(bg, bg, mask=valid)
                motion_mask = mask
                if center is None:
                    missed += 1
                    if missed >= max(2, round(fps * 0.35)):
                        center_world = None
                else:
                    detected += 1
                    missed = 0
                    center_world = np.linalg.solve(pose, [*center, 1])
                if sam is not None:
                    if sam_mask is not None:
                        raw = alpha = sam_mask
                        sam_frames += 1
                    memory.update(alpha, sam_mask is not None)
                    extraction = "SAM 2.1 Tiny tracked subject" if sam_mask is not None else "SAM 2.1 Tiny · subject unavailable"
                else:
                    raw_motion_target = mask.copy() if target_box is not None else None
                    mask, used_person = matte.refine(frame, mask, bg, prior, target_center=target_center)
                    if target_box is not None and mask.any():
                        x0,y0,x1,y1=target_box.astype(int)
                        permitted=np.zeros_like(mask)
                        permitted[max(0,y0):min(height,y1),max(0,x0):min(width,x1)]=255
                        original_pixels=np.count_nonzero(mask)
                        mask=cv2.bitwise_and(mask,permitted)
                        # If MediaPipe found a different person outside the
                        # chosen box, reject that partial cutout and retain
                        # the selected subject's own motion evidence.
                        if used_person and np.count_nonzero(mask)<0.30*original_pixels:
                            used_person=False
                            mask=raw_motion_target
                        else:
                            used_person = used_person and mask.any()
            if step is not None and sam is None:
                propagated = False
                if not used_person and person_locked and target is None:
                    mask = empty
                    if prior is not None and memory.gap<2:
                        delta = cv2.absdiff(frame,bg).max(axis=2)
                        supported = (prior>100) & (delta>12) & (valid>0)
                        if supported.sum() > max(18,np.count_nonzero(prior>100)*0.45):
                            mask = np.where((delta>8)&(valid>0),prior,0).astype(np.uint8)
                            propagated = True
                        else:
                            # A short-lived flow estimate protects the live
                            # runner during a miss, then releases occlusion.
                            mask = np.uint8(prior * 0.7)
                            propagated = True
                elif not used_person and center is not None:
                    core = cv2.erode(mask, np.ones((3,3), np.uint8))
                    confidence = np.maximum(core, np.uint8(mask * 0.54))
                    mask = refine_cutout(frame,bg,confidence,mask)
                memory.update(mask if (person_locked or used_person) else empty,used_person)
                if used_person and not person_locked:
                    if trail is not None: trail.clear()
                    if streak is not None and not streak.belongs_to(mask, pose):
                        # Preserve an early motion streak once the same subject
                        # is confirmed by person segmentation.
                        streak.clear()
                    person_locked = True
                refined += int(used_person)
                alpha = mask
                if used_person:
                    extraction = "Person model + graph-cut refinement"
                    raw = matte.raw
                elif propagated:
                    extraction = "Flow-propagated matte · no new pose"
                elif center is None:
                    extraction = "No moving subject detected"
                elif person_locked:
                    extraction = "Pose unconfirmed · cutout withheld"
                else:
                    extraction = "Motion mask fallback"
            confirmed = step is not None and (sam_mask is not None or used_person or not person_locked) and alpha.any()
            capture = alpha if confirmed else empty
            live_alpha = alpha
            if used_person and raw is not None:
                evidence = motion_mask if prior is None else np.maximum(motion_mask, prior)
                live_alpha = connected_live_alpha(alpha, raw, evidence)
            pair = None
            past = None
            if pending is not None:
                if not cut and (pending.capture.any() or confirmed):
                    pair = FramePair(pending.frame, frame)
                    past = pair.transport(pending.alpha) if pending.capture.any() else None
                future = pair.transport(live_alpha, from_next=True) if pair and confirmed else None
                pending.write(writer, stages, future)
            graded = lime_mint_grade(frame, live_alpha, power) if activation else frame.astype(np.float32)
            result = graded.copy()
            if activation:
                serial_before = trail.serial
                if confirmed:
                    trail.advance(frame.copy(), capture, pose, t)
                    saved = trail.serial != serial_before
                    if saved:
                        if not stored_poses:
                            first_color_frame = written
                        progress = min(1.0, (written - first_color_frame) / max(1, last_color_frame - first_color_frame))
                        stored_poses[serial_before] = (written, progress)
                if power:
                    visible = trail.visible(live_alpha, pose, t)
                    peak_echoes = max(peak_echoes, len(visible))
                for echo, warp, exposed, strength in reversed(visible):
                    _, progress = stored_poses[echo.serial]
                    paint_textured_pose(ghost_view, echo.frame, warp, exposed, progress, power * strength)
                    paint_textured_pose(result, echo.frame, warp, exposed, progress, power * strength)
                viewport = fixed_zoom  # fixed center crop; no subject-follow panning
                # Final foreground protection must restore the ORIGINAL person,
                # not the scene grade, over even intersecting green/blue echoes.
                live_frame = frame
                annotations = {"mask": extraction, "saved": saved,
                               "echoes": [stored_poses[e.serial][0] for e,*_ in visible]}
            else:
                # Superspeed keeps the original footage, timing, and subject
                # colors. It NEVER paints full silhouette snapshots.
                # Start the superspeed ribbon as soon as motion is detected,
                # even when person confirmation arrives in a later frame.
                early = motion_mask if step is not None and motion_mask.any() else empty
                streak_input = capture if confirmed else early
                if streak_input.any():
                    streak.advance(frame, streak_input, pose, t)
                ribbon, opacity, contraction = streak.render(frame.shape, pose, t, expected_duration)
                ghost_view = ribbon * opacity[:,:,None]
                result += opacity[:,:,None] * (ribbon - result)
                viewport = None
                live_frame = None
                annotations = {"mask": extraction, "saved": False,
                               "echoes": [], "streak_contraction": round(contraction,3)}
            pending = PendingFrame(frame,aligned_bg,motion_mask,capture,live_alpha,past,ghost_view,result,
                                   annotations, raw, live_frame, viewport)
            written += 1
        if pending is not None:
            pending.write(writer, stages, None)
    finally:
        tracked.close()
        stages.writer.close()
        if matte is not None:
            matte.close()
        cap.release()
        writer.close()
    if sam is not None and sam_frames < 2:
        subject = "a clearly visible moving person" if people_only else "one clearly visible moving object"
        raise ValueError(f"SAM could not extract the subject. Try a clip with {subject}.")
    if sam is None and people_only and not refined:
        raise ValueError("No person was confirmed in this clip. Use footage with a clearly visible person or select Moving object.")
    if written < 2 or (sam is None and detected < 2):
        raise ValueError("Too few moving-subject frames. Try one clearly visible moving subject and a slower camera pan.")
    return written, detected, refined, peak_echoes, matte is not None and matte.model is not None, sam_frames


def process_trail_video(source, output, count=8, threshold=25, activate=False, people_only=False, extraction_model="default", video_filename="trail.mp4", stages_filename="stages.mp4", target_point=None):
    sam_resolution = SAM_RESOLUTIONS.get(extraction_model)
    if extraction_model != "default" and sam_resolution is None:
        raise ValueError("Unknown subject extraction model.")
    sam = SamTracker(sam_resolution) if sam_resolution is not None else None
    frames, times, info = load_frames(source, max_frames=60, max_seconds=MAX_SECONDS)
    fps = min(info["fps"], 30)
    duration = video_duration(source, info)
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output) as tmp:
        # Apply the green activation effect at the ORIGINAL playback speed.
        # Do not retime the source: both videos use the same original frames
        # and the input audio stays synchronized with them.
        window = activation_window(fps, duration) if activate else None
        limit = MAX_SECONDS
        path = CameraPath(frames)
        target = (TargetPath(path, times, threshold, *target_point)
                  if target_point is not None else None)
        silent = Path(tmp) / "silent.mp4"
        height, width = frames[0].shape[:2]
        stages = StageRecorder(Path(tmp)/"stages.mp4", width, height, fps)
        end_frame = round(window[1] * fps) if window else math.ceil(duration * fps - 1e-8)
        # The last displayed frame can show a pose captured on the preceding frame.
        last_color_frame = end_frame - 2
        written, detected, refined, peak_echoes, matte_available, sam_frames = _render_frames(
            source, path, np.asarray(times), fps, count, threshold, silent, window, limit, last_color_frame,
            stages, people_only, sam, (window[1] + (duration * 0.15) if window else duration),
            **({'target': target} if target is not None else {}),
        )
        finished = Path(tmp) / "finished.mp4"
        subprocess.run([
            imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y",
            "-i", str(silent), "-i", str(source), "-map", "0:v:0", "-map", "1:a:0?",
            "-c:v", "copy", "-c:a", "aac", "-t", str(written / fps),
            "-movflags", "+faststart", str(finished),
        ], check=True, capture_output=True)
        finished.replace(output / video_filename)
        (Path(tmp)/"stages.mp4").replace(output/stages_filename)
    return {"video": video_filename, "frames": written, "inspection": {"video": stages_filename,
            "tile_size": [stages.tile_w, stages.tile_h], "frames": stages.details}, "fps": fps,
            "duration": written / fps, "detected_frames": detected, "person_matte_frames": refined,
            "person_model_loaded": matte_available, "peak_visible_afterimages": peak_echoes,
            "afterimages": count, "activation_window": window, "extraction_model": extraction_model,
            "sam_matte_frames": sam_frames, "sam_resolution": sam_resolution,
            "selected_subject": target_point is not None}


def process_dual_trail_video(source, output, count=8, threshold=25, people_only=False, extraction_model="default", target_point=None):
    """Make TWO distinct MP4s from the same unmodified source upload.

    Both outputs decode the ORIGINAL video at normal speed. Activation uses
    a timed green grade and persistent colored poses; Superspeed uses only
    a diffuse streak, retaining the original colors and timing.
    Each result has its own inspectable stage recording and metadata.
    """
    print("Time Weaving: 1/2 rendering normal-speed green activation", flush=True)
    activation = process_trail_video(
        source, output, count, threshold, True, people_only, extraction_model,
        video_filename="activation.mp4", stages_filename="activation_stages.mp4",
        **({'target_point': target_point} if target_point is not None else {}),
    )
    print("Time Weaving: 2/2 rendering original-speed superspeed streak", flush=True)
    superspeed = process_trail_video(
        source, output, count, threshold, False, people_only, extraction_model,
        video_filename="superspeed.mp4", stages_filename="superspeed_stages.mp4",
        **({'target_point': target_point} if target_point is not None else {}),
    )
    print("Time Weaving: both outputs completed", flush=True)
    # Top-level fields retain compatibility with single-video consumers.
    return {**activation, "output_mode": "both",
            "outputs": {"activation": activation, "superspeed": superspeed}}
