# Time Weaving | Motion Story

Time Weaving is a local computer vision project for turning a short video of one moving subject into a motion trail video or a single photograph. The **Motion Trail Video** studio generates **two downloadable MP4 outputs from a single upload**: **Activation** retains the original video speed with persistent, detailed colored copies of distinct poses, a lime-graded scene with the live subject in original colors, and a fixed 1.12× center-frame digital crop (no camera tracking); **Superspeed** preserves original colors and playback timing, drawing only one diffused streak along the path that contracts inward at the end. Each result has its own interactive processing breakdown and frame inspector. The **Photo Studio** produces a PNG that combines selected moments and lets you compare them with evenly spaced poses.

## Quick start

Use Python 3.10–3.12, Git, and a platform with a compatible MediaPipe wheel. Run the setup from the repository root. [`requirements.txt`](requirements.txt) installs the app, MediaPipe Pose, and SAM 2.1 Tiny into one environment.

On macOS or Linux:

```sh
python -m venv .venv
source .venv/bin/activate
SAM2_BUILD_CUDA=0 python -m pip install -r requirements.txt
python run.py
```

In Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
$env:SAM2_BUILD_CUDA = '0'
python -m pip install -r requirements.txt
python run.py
```

`SAM2_BUILD_CUDA=0` skips compiling SAM’s optional CUDA extension. SAM uses CUDA when available and CPU otherwise.

Open [Motion Trail Video](http://127.0.0.1:8000/), select **Use sample runner**, then **Generate both videos**. The sample switches the subject setting to **Moving object**. Choose **Photo studio** in the header to open the still-image workflow.

If port 8000 is occupied, run `python -m uvicorn server:app --host 127.0.0.1 --port 8001` and open [the app on port 8001](http://127.0.0.1:8001/).

### Extraction options

| Extraction option | How it works |
| --- | --- |
| **Standard** with **Moving object** | Background subtraction finds the dominant moving region. GrabCut refines its boundary when there is enough evidence. MediaPipe can refine the cutout if it detects a person. |
| **Standard** with **Person only** | MediaPipe Pose supplies body landmarks and a person mask. GrabCut and guided filtering refine the cutout. **Person only** is the default for uploads. |
| **SAM 2.1 Tiny (Fast)** or **Full resolution** | The motion mask supplies a bounding-box prompt, and SAM tracks the subject across frames. Fast uses 512 × 512 internally. Full resolution uses 1024 × 1024. Both use the same output size and frame rate. **Person only** uses MediaPipe to confirm the subject before SAM tracks it. |

Download Meta’s checkpoint to use either SAM preset:

```sh
python -c "from pathlib import Path; Path('models').mkdir(exist_ok=True)"
curl -fL https://huggingface.co/facebook/sam2.1-hiera-tiny/resolve/main/sam2.1_hiera_tiny.pt -o models/sam2.1_hiera_tiny.pt
```

Use `curl.exe` for the download in PowerShell. CPU renders can take several minutes. Set `TIMEWEAVE_SAM_CHECKPOINT` if the checkpoint is stored elsewhere.

## Motion Trail Video

1. Upload an original video or choose **Use sample runner**. Select **Trail subject**, **Extraction model**, and the pose-sampling detail level (2–16).
2. Press **Generate both videos**. The server produces **two independent results from the same original upload**, not two variations of a retimed output:
   - **Activation (`activation.mp4`):** the footage stays at normal speed; lime grading fades in during the middle section and changes the scenery while preserving the live subject’s original skin and clothing colors. Detailed, tinted afterimages persist throughout activation, and a fixed 1.12× center-frame crop slightly enlarges the scene without panning.
   - **Superspeed (`superspeed.mp4`):** the original frame timing, natural scene colors, and original audio (when present) are retained. Only **one soft, directional streak** made from the subject's original colors is drawn along the path, with no identifiable copied faces, hands, or limbs. The streak accelerates inward and contracts at the end. **No slow motion or camera-follow zoom.**
3. The page shows **two players and two separate Download MP4 buttons**, plus a frame-inspection button for each result. The server terminal announces rendering stages **1/2** and **2/2**. Processing of the two versions is sequential; choosing SAM means its model is run once per output, which can be slow on a CPU.

**Live-subject color:** Activation grades the **background**, not the moving subject. The person is composited in their natural source-frame colors (skin, clothing, and shading) above the green-to-blue afterimages. Foreground-mask accuracy affects how cleanly this separation works.

**Playback-speed note:** Both videos use the original source's playback speed and audio timing. Activation applies its green background grade and accumulated afterimages only during a frame-aligned window (approximately the middle 70% of the clip), smoothly fading in and out. It no longer creates an FFmpeg slow-motion or interpolated copy. SAM inference can use CUDA when available; video decoding, compositing and encoding use their existing implementations.

The renderer estimates camera motion using Lucas–Kanade feature tracking and a RANSAC similarity transform. A pixel-wise median of aligned frames estimates the background. Strong and weak motion thresholds locate the subject, while a brightness and color comparison suppresses likely shadows. The selected extraction method refines the cutout.

In Activation, the renderer captures a distinct pose only when sufficient shape/position changes have occurred and enough time has passed, retaining original RGB textures and their own green-to-blue tint. It keeps saved poses visible throughout the active window, and fades their overall appearance with the activation window; early pictures are not expired by age. The activation scene grade is composited before restoring the ungraded, original-color live subject above the tinted afterimages, then the final composite receives a **fixed 1.12× digital crop around the frame center**. It enlarges only actual pixels from the source; there is **no subject-follow camera movement**, no dynamically recentered crop, and no stretched border content. Set `ACTIVATION_ZOOM = 1.0` in `timeweave/effects.py` to disable even the fixed zoom. Superspeed keeps the original framing. In Superspeed, the renderer uses moving-subject color samples to draw and blur a single world-aligned ribbon; it never uses distinct full-body pose silhouettes. At the end, the ribbon contracts toward the live subject while the underlying footage remains unchanged. A peak afterimage count is only relevant to Activation.

### Output files and API

Under `outputs/<job_id>/`, the two video files are `activation.mp4` and `superspeed.mp4`; their inspection videos are `activation_stages.mp4` and `superspeed_stages.mp4`. In API requests use `output_mode=both`. The response includes `outputs.activation` and `outputs.superspeed`, each with its own `video`, `duration`, `fps`, and `inspection` data. `output_mode=activation` and `output_mode=video` are still accepted for single-output API clients. `output_mode=photo` is unchanged.

### Inspect the render

- **How your motion trail was made** shows six synchronized stages from the rendered upload. Scrub the shared timeline to compare the source frame, aligned background, motion mask, subject cutout, afterimages, and final composite. Expand a method note to see how that stage works. The cutout note describes the extraction method used and the status of the displayed frame. The final composite stage shows the fixed center crop only in Activation; extraction stages remain in original image coordinates.
- **Inspect this frame** opens the detailed nine-stage inspector at the current preview time. It includes the person probability or SAM mask, live protection mask, and protection overlay. Zoom in or select an afterimage timestamp to inspect the pose that produced it. Both views use the original-speed output timeline.

## Photo Studio

Open **Photo studio** from the video page or go to [Photo Studio](http://127.0.0.1:8000/web/index.html). Upload a clip or choose **Try the sample motion**, select 2–10 moments and a composition style, then generate the image. Toggle between **Optimized** and **Fixed Interval**, use **Show Comparison** to view them side by side, and click a subject or timeline thumbnail to jump to the source timestamp. Download the PNG with **Download Postcard**.

Photo Studio is the original Mode A implementation. It estimates a static background with a temporal median and extracts the dominant foreground with thresholding, morphology, and connected components. The two selection methods share the same frames, masks, and compositor. The optimized selector uses a greedy pass and three rounds of local swaps to balance pose quality, spatial diversity, time coverage, minimum time gap, and pairwise silhouette overlap. **Clean** weighs overlap more heavily, **Dynamic** favors spatial diversity, and **Balanced** trades between them. The photo pipeline layers the selected cutouts over the background and writes a pixel-ID map to support clicks on the finished image. [Selection objective](docs/REPORT_DRAFT.md#2-method)

## Inputs and local files

- Both studios work best with one clearly separated moving subject and a short clip, ideally 5–15 seconds. Use a fixed camera for Photo Studio. Motion Trail Video can handle gentle pans when enough background stays visible. Strong parallax, low light, busy backgrounds, and multiple crossing subjects can degrade extraction.
- The upload limit is 120 MB. The app accepts MP4, MOV, AVI, MKV, WEBM, and M4V. H.264 MP4 is a good starting point when a codec gives trouble. Processing uses up to 25 seconds of source footage and a maximum working width of 640 pixels. Video output runs at up to 30 fps and includes AAC audio when present.
- Uploads and outputs stay under `outputs/<job_id>/` on the computer running the app. **Clear** in Photo Studio deletes its current job. The video page removes the previous job (both outputs) after a successful rerender. A downloaded copy is stored wherever the browser saves it.

## CLI, tests, and evaluation

Run these commands from the repository root in the activated environment. The first produces still-image output from the bundled six-second synthetic runner. The benchmark produces `outputs/demo_benchmark.csv` with overlap, pose spread, and coverage metrics across the three styles and several moment counts.

```sh
python -m timeweave assets/demo_runner.mp4 --output outputs/my_result --moments 5 --style balanced
python scripts/benchmark_demo.py
python -m pip install pytest httpx
python -m pytest tests -q
```

The synthetic runner has deliberately uneven movement. Its measurements illustrate how timestamp selection affects the composition. Viewer preferences and performance on real footage require separate evaluation. [Sample generator](generate_demo.py)

### DAVIS 2017

Download the **TrainVal Images and Annotations at 480p** and extract the dataset so it contains matching `JPEGImages/480p/<sequence>/` and `Annotations/480p/<sequence>/` directories. Replace `sequence_name` with the sequence to evaluate. [DAVIS 2017 dataset and tools](https://davischallenge.org/davis2017/code.html)

```sh
python scripts/evaluate_davis.py --davis-root /path/to/DAVIS --sequence sequence_name --object-id 1 --moments 5 --style balanced --output outputs/davis_trial
```

The adapter selects one annotated object by palette ID. It uses the supplied masks for the composition comparison and separately measures IoU between the automatic photo masks and the annotations. It writes the two composites and `davis_mask_evaluation.json`. The included [report draft](docs/REPORT_DRAFT.md) records synthetic results and leaves real-data evaluation open.

## Project files

| Path | Contents |
| --- | --- |
| [`run.py`](run.py) and [`server.py`](server.py) | Local server and upload, render, and result endpoints |
| [`timeweave/`](timeweave/) | Video tracking, compositing, inspection, and photo selection |
| [`web/`](web/) | Both studios, frame inspector, and generation flow |
| [`assets/`](assets/) | Synthetic runner, panning input, and earlier rendered examples |
| [`scripts/`](scripts/) and [`tests/`](tests/) | Benchmarks, DAVIS adapter, and automated tests |
| [`docs/`](docs/) | Course proposal, report draft, and presentation outline |

For API clients, `POST /api/process` accepts an upload and `POST /api/demo` renders the bundled runner. Use `output_mode=photo`, `video`, or `activation`. Video clients can set `extraction_model=default`, `sam_fast`, or `sam`, and `people_only=true` to require person confirmation. The API defaults to `photo` and `people_only=false`. With the server running, [FastAPI’s interactive documentation](http://127.0.0.1:8000/docs) lists the request fields and endpoints.

## References and course material

- Course material on sequence models and video textures provides context for the time-based effect. Related work includes Schödl et al., *Video Textures* (SIGGRAPH 2000), Rav-Acha et al., *Making a Long Video Short: Dynamic Video Synopsis* (CVPR 2006), and chronophotography.
- The video pipeline adapts classical camera alignment, shadow suppression, graph-cut refinement, and guided filtering. [OpenCV motion estimation](https://docs.opencv.org/4.x/d4/d2c/group__videostab__motion.html) · [Shadow suppression](https://vast.uccs.edu/~tboult/frame/horprasert/) · [GrabCut](https://www.microsoft.com/en-us/research/publication/grabcut-interactive-foreground-extraction-using-iterated-graph-cuts/) · [Guided image filtering](https://people.csail.mit.edu/kaiming/publications/eccv10guidedfilter.pdf)
- The optional SAM path uses Meta’s video predictor. Robust Video Matting is related work on using temporal information to improve foreground extraction. [SAM 2](https://github.com/facebookresearch/sam2#video-prediction) · [Robust Video Matting](https://openaccess.thecvf.com/content/WACV2022/html/Lin_Robust_High-Resolution_Video_Matting_With_Temporal_Guidance_WACV_2022_paper.html)
- Project materials for the course are available in the [proposal](docs/PROPOSAL.md), [report draft](docs/REPORT_DRAFT.md), and [presentation outline](docs/PRESENTATION_OUTLINE.md).

## Adjust the video effect yourself

- **Superspeed streak contraction speed:** open `timeweave/effects.py` and change `STREAK_IDLE_CONTRACT_SECONDS = 0.34` (contraction after motion stops) and `STREAK_END_CONTRACT_SECONDS = 0.40` (contraction at the end of the clip). Smaller values mean a faster pull-in. `STREAK_IDLE_HOLD_SECONDS = 0.16` is the wait after movement stops; `STREAK_END_LEAD_SECONDS = 0.45` is how early the end contraction starts. `STREAK_ACCELERATION_POWER = 2.0` changes the ease/acceleration shape, not the underlying clip speed. `SpeedStreak(max_age=1.0)` controls streak history length. **Superspeed itself plays at the source's normal speed** (see `process_dual_trail_video()` in `timeweave/video.py`).
- **Activation timing (no slow motion):** `timeweave/activation.py`, inside `activation_window()`. The green grade and persistent afterimages turn on at about 15% of the clip and fade off by about 85%. The original footage and audio always play at **1.0×** speed. Adjust the `0.15` and `0.85` fractions to change when the effect starts and ends.
- **Lime/green scenery color:** `timeweave/effects.py`, at `SHADOW = _bgr('#052716')`, `DARK_GREEN = _bgr('#14682E')`, and `LIME = _bgr('#2DFF3B')`. A midtone green stop is inside `lime_mint_grade()` (`_bgr('#24B82F')`). Change these hex anchors to adjust the activation **background**. The live subject retains original colors.
- **Green-to-blue afterimage colors:** `timeweave/video.py`, `GREEN_HUE = 120` and `BLUE_HUE = 240`, used by `trail_color()`. These are OpenCV HSV hues expressed in *degrees*, because the conversion uses floating-point HSV. Smaller/larger values adjust afterimage hue, separately from the background. `0.46 * original + 0.54 * tinted` in `paint_textured_pose()` controls color tint strength.
- **Static zoom amount:** `timeweave/effects.py`, `ACTIVATION_ZOOM = 1.12`. Use `1.0` for no zoom; it never tracks the subject.

Restart `python run.py` after changing these settings and re-render: previous MP4 files do not update automatically.

### Choosing the correct person in multi-person videos

If two people are present (for example, a puncher and their partner), the
largest moving region may not be the person you want. Before selecting **Generate
both videos**, use the new **Choose the person to follow** preview:

1. Upload the **original source video**, not a previously rendered trail.
2. Pause on a frame where the intended person is clearly visible **and moving**.
3. Click the center of that person's body in the source preview. A yellow marker
   shows the selected point and the timestamp. Click again to change the choice.
4. Generate both videos. The same selected subject guides foreground extraction
   and SAM's initial prompt in **both** activation and superspeed.
5. Choose **Clear subject selection** to restore the original automatic behavior.

The target selector finds the connected moving subject nearest to the click
at that time, then follows its position **forward and backward** across the
sampled frames. When the selected person is missing, it avoids automatically
switching to a larger moving subject. The chosen timestamp must be within the
first 25 seconds of the clip. If the selected frame has no separable moving
subject, the website asks you to select a different moving frame. Close
occlusions, similar clothing, and crossing subjects can still cause imperfect
tracking; SAM segmentation is preferable for difficult scenes.

API users can pass `target_x` and `target_y` as normalized values (0–1) and
`target_time` as seconds. All three must be provided together; omission retains
the earlier automatic selection behavior. Photo Studio is unchanged.

### Choosing the correct subject in a two-person video

The trail video studio has an explicit **paused-frame box picker** (instead of
clicking the native player, which can interfere with playback controls). Upload
the **original** clip and scrub to a clear view of the person you want. Click
**Draw selection box** and drag a tight rectangle enclosing **that person only**.
If your MOV file cannot play in the browser, click **Browse extracted frames (MOV fallback)**: the server decodes a set of JPEG thumbnails, and you can choose a frame without needing browser MOV support. Click **Preview selected subject** before generating: the green overlay indicates
which moving pixels the Standard detector associates with the target; a yellow
box with no green overlay means a reliable motion cutout was unavailable at that
instant. In that case, pick another frame where the person is moving or use
**SAM 2.1 Tiny** for more difficult scenes. Click **Generate both videos** to
apply the selected subject to activation and superspeed.

The selection coordinates are relative to the original frame, independent of
browser size, and are passed to the server as normalized `target_box_x0`,
`target_box_y0`, `target_box_x1`, and `target_box_y1` along with the selected
center and timestamp. The tracker carries this region through the shot without
falling back to the largest moving person. SAM receives the selected rectangle
as an explicit prompt, including when the chosen person is briefly still.
The Standard detector uses the box to keep nearby subjects out of its mask.
**Limitations:** crossing/occluded people, masks that merge at contact, and
fast subject movement can still be difficult. The green overlay validates the
initial detection, not every future frame. The rest of Photo Studio and both
video effects are unchanged.
