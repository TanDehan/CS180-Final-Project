# Fixed center-frame zoom and editable speed/color settings

- Removed the subject-following camera motion from Activation; no detected subject coordinates influence output framing.
- Retained fixed **1.12× digital zoom** around the frame center. The crop stays entirely inside the recorded pixels; set `ACTIVATION_ZOOM=1.0` to disable zoom.
- Superspeed's normal-speed footage and single color streak are unchanged. Photo Studio and subject extraction/tracking are unchanged (mask tracking is needed for trail generation).
- Exposed streak contraction timing variables in `timeweave/effects.py`. See README **Adjust the video effect yourself** for exact control locations, including slow-motion retiming and background/afterimage color anchors.
- Updated fixed-zoom regression tests and website wording.
