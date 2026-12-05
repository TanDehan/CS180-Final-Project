# Subject-picker correction

This version builds on `CS180_Time_Weaving_Choose_Subject_Fix.zip`.

- Replaces click-on-video targeting (which conflicts with playback controls) with
  **Draw selection box** on an explicitly paused frame.
- Uses a canvas aligned to the original video dimensions so the chosen rectangle
  corresponds to the actual source image, not a stretched or letterboxed preview.
- Adds **Browse extracted frames (MOV fallback)** for videos the browser cannot display. The server decodes thumbnails with OpenCV so the same box picker still works.
- Adds **Preview selected subject**: server analyzes the selected frame with the
  real detector and returns a PNG showing detected moving pixels in green.
- Passes the explicit rectangle to the renderer, tracks it in both directions,
  and does not replace the selected person with the largest moving foreground.
- Supplies the box directly to SAM as an initialization prompt, even if the
  subject is briefly motionless when selected.
- Restricts Standard extraction and refined person masks to the selected target
  region to reduce captures of nearby people.
- Preserves normal-speed activation, green grade, natural-color live subject,
  fixed center zoom, detailed afterimages, and early-onset superspeed streak.

Known limitation: the motion-mask preview is not a guarantee of identity through
occlusions or crossing subjects. With intertwined people, the SAM option is
recommended. The server may need a short period to inspect the uploaded clip.
