# Explicit subject selection — December 4, 2026

Based on `CS180_Time_Weaving_Normal_Speed_Green_Activation.zip`.

## Problem

With two people moving, the automatic connected-component selector tends to
choose the largest visible moving object, and a whole-scene person detector can
confirm the wrong person. This contaminates both activation afterimages and
the superspeed streak.

## Solution

- Added an optional clickable source-video preview on the video studio. Pause at
  a useful action frame and click the intended person's torso. The browser
  sends normalized `target_x`, `target_y`, and `target_time` with both outputs.
- Added `timeweave/target.py` to anchor the selected motion component and
  propagate location hints both earlier and later in the scene, using existing
  camera alignment. If no matching component is found, it does not switch back
  to the largest mover.
- `subject_mask()` now supports strict, user-guided component selection.
- In manual mode, MediaPipe sees a crop centered on the selected person rather
  than detecting from the entire scene first.
- Both Standard and SAM 2.1 Tiny prompting follow the same selected target.
- Preserved all previous video appearances: normal-speed activation, lime
  scenery, naturally colored live subject, colored afterimages, fixed zoom,
  and earlier superspeed streak onset. Photo Studio was not modified.
- Fixed an unrelated frontend reference to an undefined `slow` variable, which
  could display an erroneous failure after a successful dual render.

## Limitations

Click during visible movement so the program can distinguish the person from
the static background. Crossing/fully overlapping people may still confuse
motion-based identity tracking, especially when using Standard extraction.
SAM can often produce cleaner boundaries but also depends on a good initial
prompt. The attached demo previews are synthetic, not evidence of robustness
on the user's original two-person footage.

## Verification

- 43 fast tests passed (including 4 new subject-choice regression tests).
- An actual demo source generated both activation and superspeed MP4s using
  a manually chosen subject; both durations were 2.92 seconds.
- Full SAM checkpoint and real two-person footage were not exercised here.
