# Time Weaving — Dual video output update

- **One upload, two separate files:** Activation (`activation.mp4`) retains the half-speed tinted, detailed, persistent afterimages and the 1.12× subject-follow effect. Superspeed (`superspeed.mp4`) is independently rendered from the **original, unretimed source** with original colors and original timing. Its diffuse single-color streak is drawn from sampled subject colors, never from preserved limb/face snapshots, and contracts toward the live actor.
- **Two previews and downloads:** The website now renders both MP4s per job, with separate players, file links and independent frame inspection buttons. The main analysis view can show either mode.
- **API:** `POST /api/process` or `/api/demo` with `output_mode=both` returns `outputs.activation` and `outputs.superspeed`. Older `photo`, `activation`, and `video` modes still work.
- **Performance:** `timeweave/activation.py` now defaults to FFmpeg `minterpolate=blend` to avoid the previous hour-long CPU MCI pass. Set `TIMEWEAVE_INTERPOLATION=mci` to opt back into slow motion-compensated interpolation, or `dup` for basic frame duplication. Each output is processed independently; SAM may run twice and remains expensive on CPU.
- **Compatibility:** Photo Studio remains unchanged, as do existing single-mode API calls. The second file is not produced by speeding up the first. The input must be the original uploaded video to retain its actual color and motion timing.
- **Tests:** New `tests/test_dual_outputs.py` covers two-pass dispatch, original-source preservation, API response files, and the faster interpolation selection. Existing homepage test updated for the new button label.

## Verified

- Full API `POST /api/process` using a 2.8-second synthetic video returned HTTP 200 and both MP4s plus two inspection videos, all accessible via HTTP 200.
- Result durations: Activation 4.83 s; Superspeed 2.83 s (unchanged from source).
- Automated tests: 36 passed; one long mocked-SAM integration test exceeded the available runtime limit and remains unverified in this session.
- JS syntax parsing, Python compilation, and HTML control-ID uniqueness checks passed.
- Two reduced-resolution synthetic quick previews are included in `demos/`.
