# Activation follow-camera: bounded digital zoom

- Replaced activation's `cv2.warpAffine(..., borderMode=cv2.BORDER_REPLICATE)` camera follow with a true digital **crop-and-resize**.
- The tracked crop is constrained entirely within the recorded video frame, preventing stretched bands of edge pixels when the subject approaches the recording boundary.
- Retained the previous 1.12x zoom factor and temporal smoothing. The subject is centered when enough source pixels exist and shifts away from center at the frame edges rather than inventing unrecorded background.
- Only the activation output is digitally cropped; normal-speed superspeed retains its original framing, and Photo Studio is untouched.
- Updated unit tests to verify real image content is used at every edge, and revised the README.

**Limitation:** No digital zoom can reveal scenery outside the original recording. Keeping a person perfectly centered at the extreme edge would require a significantly stronger crop, or synthetic generation of scenery. This update prefers natural scale and no invented pixels.
