# Motion trail video edition

For footage of people, use Python 3.10–3.12 on a platform with a compatible MediaPipe wheel. Run these commands in a fresh virtual environment from the folder containing run.py.

```shell
python -m pip install -r requirements-person.txt
python run.py
```

Open http://127.0.0.1:8000, choose **Use sample runner** or upload a clip, select **Generate trail video**, then play or download the MP4. The Generate button uses the current renderer. Pre-rendered assets show the earlier renderer. The Photo studio link opens the previous still-image interface.

### Inspecting extraction frame by frame

After a render, play or scrub the nine processing stages on a single timeline. Pause the main preview and select **Inspect this frame** to open that instant. Switch among Source, Background, Motion mask, Subject cutout, Afterimages and Composite. Person probability shows the accepted model prediction before joint clipping. Live protection shows the final compositing mask and Protection overlay places it over Source. Select 2× or 4× and click the limb to inspect it. In Afterimages, select a contributing pose timestamp to jump to the cutout originally stored. The timestamp and frame count are on the output timeline, including slow motion. All nine tiles come from the same rendering pass. The extra inspection video increases encoding time and disk usage; the Download MP4 control downloads the standalone final result.

### Subject extraction

The video path combines a registered background, strong and weak motion thresholds, and a person probability mask when the person dependencies are installed. GrabCut refines uncertain pixels using foreground and background color models. A source-guided filter softens boundaries. Backward optical flow carries recent person evidence between frames. On a missed detection, corroborated flow can protect the current subject for up to two frames; those inferred masks cannot seed new afterimages. A likely scene cut clears the history. During brief registration failures, saved poses follow consecutive-frame camera motion or hold their last placement and continue fading. The raw motion mask intentionally remains visible separately from the refined cutout in the inspector.

The refinement adapts [GrabCut](https://www.microsoft.com/en-us/research/publication/grabcut-interactive-foreground-extraction-using-iterated-graph-cuts/) with automatic initialization and [guided image filtering](https://people.csail.mit.edu/kaiming/publications/eccv10guidedfilter.pdf). [Robust Video Matting](https://openaccess.thecvf.com/content/WACV2022/html/Lin_Robust_High-Resolution_Video_Matting_With_Temporal_Guidance_WACV_2022_paper.html) is related work on temporal guidance. Our implementation uses classical optical flow and the existing person model.

#### SAM 2.1 Tiny

Use a fresh Python 3.10–3.12 environment. Install the optional dependencies and download Meta’s checkpoint from the directory containing `run.py`. SAM uses CUDA when available and CPU otherwise. CPU rendering may take several minutes per clip.

```shell
SAM2_BUILD_CUDA=0 python -m pip install -r requirements-sam.txt
mkdir -p models
curl -fL https://huggingface.co/facebook/sam2.1-hiera-tiny/resolve/main/sam2.1_hiera_tiny.pt -o models/sam2.1_hiera_tiny.pt
python run.py
```

Select **SAM 2.1 Tiny (Fast)** under **Extraction model**, then load a clip or use the sample runner. Fast processes each frame at 512 × 512 internally. **Full resolution** uses 1024 × 1024 for finer edges and small subjects. Both presets render at the same output size and frame rate.

The motion mask supplies the initial bounding box. **Person only** also requires MediaPipe to confirm the subject before SAM starts tracking. The inspector shows the **SAM mask** for each frame, and the render summary reports how many frames supplied a tracked mask. Both `/api/process` and `/api/demo` accept `extraction_model=sam_fast` for Fast and `extraction_model=sam` for Full resolution. Set `TIMEWEAVE_SAM_CHECKPOINT` to load the checkpoint from a different location.

### Updating the video studio

The upload form defaults to Person only. Only a confirmed human silhouette can seed a trail, and graph-cut refinement is bounded by support from the person model and body landmarks. Choose Moving object for nonhuman subjects or the synthetic demo. The optional people_only API field defaults to false for older clients.

The slider requests 2–16 distinct historical poses. Increasing it reduces the movement required to store a new pose. The renderer compares the camera-aligned last capture to the current silhouette, using both the foreground centroid displacement in body-size units and the fraction of newly exposed or vacated silhouette. A time-based low-pass filter stabilizes the capture decision. This lets a planted subject generate trails through limb movement alone. The renderer draws recent visible poses in chronological order, giving each pose a smooth onset, brief hold, and gradual fade. Capture continues when the display reaches capacity. The renderer uses intermediate observed silhouettes and short, mutually consistent forward/backward flow paths for a lower-opacity fill behind the distinct poses. Camera compensation removes the pan component of each path. The final composite uses a separate live protection mask: past and next-frame evidence can recover missing live pixels without admitting them into the echo history. Layers can overlap at higher densities. The result reports both the requested count and peak drawn; the inspector lists individual pose timestamps. At entry, exit, scene changes or missed detections there may be fewer usable poses.

The checked activation control slows the middle 70% of the input to half speed and fades in a cool background grade. The timing is a fraction of the clip, not a learned action detector. FFmpeg interpolates the source before the ghosts are added and retimes the audio when present. Disabling activation retains the vivid afterimages at normal speed. Registered masks determine which copies are visible.

### Earlier camera-compensation update

Add timeweave/motion.py. Replace timeweave/video.py and web/video.html. Restart the local server. No new packages are required for this update. The sample outputs are assets/sample_trail.mp4 and assets/pan_trail.mp4. Compare the latter with its input, assets/pan_runner.mp4, a simulated camera pan cropped from the synthetic runner.

### How the new effect works

Sparse Lucas–Kanade feature tracking and a RANSAC similarity transform align neighboring views. A median of registered frames estimates a local background. Each past silhouette is projected into the current camera view before blending. Unsupported borders are masked out. When anchor registration recovers, the renderer reconnects its coordinate system to the existing trail. The subject starts as the largest eligible moving component and subsequent frames favor motion near its previous position.

Cast-shadow suppression compares a pixel to a brightness-scaled version of the registered background. A darker pixel with similar chromaticity is excluded from the ghost. Dark clothing can satisfy that rule too. The live image retains its original lighting and shadows.

Each captured pose keeps its own color. The earliest poses are green, and later poses progress through teal toward blue over the clip or half-speed effect window. Brightness comes from the historical silhouette. EchoTrail.advance in timeweave/echo.py controls the displacement between copies. The video uses up to 30 fps, 640 pixels wide, and the first 25 seconds of supported short clips. Source audio is encoded as AAC when present.

The camera model assumes much of the scene shares one apparent motion. Strong parallax, low light, multiple crossing people, or large independently moving background objects can break that assumption. The tests use synthetic footage.

Research references: [OpenCV global motion estimation](https://docs.opencv.org/4.x/d4/d2c/group__videostab__motion.html), [Horprasert et al. on separating brightness and chromaticity](https://vast.uccs.edu/~tboult/frame/Horprasert/), and [OpenCV HSV conventions](https://docs.opencv.org/4.11.0/df/d9d/tutorial_py_colorspaces.html).

## Original photo studio documentation

# TIME WEAVING — Motion Story (Mode A)

**A working local-first interactive website for composing a single photograph from multiple moments in a video.**

This is an implementation of Mode A: one dominant moving subject, reconstructed static background, selectable narrative poses, and a downloadable *chronophotographic* composition. It compares a fixed-interval baseline with an optimized selection method. The website allows users to click a displayed subject to jump to the original timestamp, switch selection methods, change the number of moments, and choose among Clean, Balanced, and Dynamic composition styles.

**No special camera, projector, cloud, paid API, or GPU is needed.** A CPU laptop works. A GPU is not used. The included original 6-second synthetic video makes the demo usable offline. Your own videos can be processed locally.

## 1. Quick start

Install **Python 3.10 or newer**. Open a terminal in this project folder.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
python run.py
```

Open **http://127.0.0.1:8000** in your browser. Do not open `web/index.html` directly: the website needs the Python API running.

If port 8000 is occupied, use:

```bash
uvicorn server:app --host 127.0.0.1 --port 8001
```

Then open http://127.0.0.1:8001.

## 2. Using the website

1. Click **Try the sample motion**, or drag an MP4, MOV, WebM, AVI, MKV, or M4V video into the upload area.
2. Set **Number of moments** (2–10) and **Composition style**.
3. Click **Generate Motion Story**.
4. Compare **Optimized** and **Fixed Interval**.
5. Click a subject or a timeline thumbnail to jump to the original video timestamp.
6. Download the output PNG. The **Show Comparison** button displays the methods side by side.
7. **Clear** deletes the processed job directory on the local server.

### What videos work best?

- **Fixed camera** (put your phone on a table / use a webcam or a static downloaded clip).
- **One clearly separated moving subject** (person walking, cyclist crossing, animal running).
- **5–15 seconds**, ideally landscape; avoid sharp camera pans, zooms and busy moving backgrounds.
- MP4 (H.264) is the most portable format. Very large or codec-specific files may fail in OpenCV.
- Source upload limit: **120 MB**. Processing is capped at 25 seconds, at most 120 sample frames, and 640-pixel width.
- Most effective if the person changes position rather than running in place throughout.

The automatic extraction is **not a neural person-segmentation model**. It is a temporal-median background subtraction pipeline and can fail when the camera moves, shadows are strong, or foreground and background look alike. Advanced controls let you adjust the pixel-change threshold. For the official DAVIS experiment, use supplied dataset object masks to avoid confounding pose selection with segmentation mistakes.

## 3. How it works

**Pipeline:** Decode video → estimate static background → extract dominant moving foreground mask → construct candidate pose/timestamp list → select K moments → composite cutouts → write per-pixel click-ID map → render interactive website.

- **Background** = per-pixel median across sampled frames.
- **Foreground** = RGB channel change from background, Gaussian smooth, threshold, morphology, dominant connected component, hole-fill.
- **Moment quality** combines sharpness, area stability and edge clipping.
- **Selection methods:**
  - `uniform`: K equally spaced candidates from the valid tracked moments.
  - `optimized`: deterministic greedy selection plus 3 rounds of local swaps, balancing subject overlap, position diversity, selected time span, minimum temporal gap, and pose quality.
- **Compositing:** sorted-by-time cutouts layered over the reconstructed background with feathered mask boundaries.
- **Interaction:** an auxiliary PNG stores the layer ID at each foreground pixel; the browser decodes that ID on click and seeks the source video to the recorded timestamp.

### Optimization objective

The implemented heuristic maximizes

```
quality_weight * mean_subject_quality
+ diversity_weight * mean_bounded_center_distance
+ span_weight * selected_time_span_fraction
+ temporal_weight * minimum_time_gap_ratio
- overlap_weight * mean_pairwise_foreground_IoU
```

Clean weighs overlap heavily; Dynamic emphasizes spatial diversity; Balanced sits between. This score is **a heuristic and is not a universally validated perceptual metric**. It can favor a poor visual composition for certain clips. It is a real implemented optimization, not an AI-generated image.

### Why the comparison is meaningful

The methods use identical input frames, foreground masks, compositing logic and count K. They differ **only in which timestamps they select**. This is a controlled ablation of selection policy, not a comparison of completely different software stacks.

## 4. Demo and tests

A bundled, synthetic video (`assets/demo_runner.mp4`) was programmatically generated by `generate_demo.py`. Its deliberately nonuniform subject trajectory produces repeated positions under fixed-interval sampling. It is an illustrative test, **not a benchmark on real footage**.

Run the demonstration from command line:

```bash
python -m timeweave assets/demo_runner.mp4 --output outputs/my_result --moments 5 --style balanced
```

Run automated tests (pytest is a development dependency):

```bash
pip install pytest httpx
python -m pytest tests -q
```

Run the multi-style demo benchmark:

```bash
python scripts/benchmark_demo.py
```

Produces `outputs/demo_benchmark.csv` with subject overlap, center spread, time coverage, and pixel coverage for styles Clean/Balanced/Dynamic at K=3,5,7. **Low overlap alone is not equivalent to better aesthetics.** Compare images and gather human preference ratings as well.

## 5. DAVIS 2017 evaluation (external dataset, not bundled)

Official dataset/downloads: https://davischallenge.org/davis2017/code.html

Download DAVIS 2017 **TrainVal Images and Annotations at 480p**. Unzip to a directory with this structure:

```
DAVIS/
  JPEGImages/480p/<sequence_name>/00000.jpg ...
  Annotations/480p/<sequence_name>/00000.png ...
```

Run the same selection algorithms using official ground-truth masks for one object:

```bash
python scripts/evaluate_davis.py \
    --davis-root /path/to/DAVIS \
    --sequence <sequence_name> \
    --object-id 1 --moments 5 --style balanced \
    --output outputs/davis_trial
```

On Windows PowerShell put this on one line or use backticks (`) instead of backslashes.

The adapter treats palette indices as object IDs; 0 is background. The output includes `optimized.png`, `uniform.png`, masks, timestamps, and `davis_mask_evaluation.json`. The IoU result compares **automatic median-background extraction to official DAVIS segmentation masks**; the *composition* evaluation uses those official masks. The adapter expects one foreground object ID and does not perform robust multi-object tracking. For any DAVIS sequence, verify the selected object appears often enough and the camera is sufficiently steady for the temporal-median background.

**As of project packaging, no official DAVIS benchmark has been run and none is claimed in the sample report.** Download rights and dataset license remain with the original provider.

## 6. Project organization

```
Time_Weaving_Motion_Story/
├── server.py                 FastAPI upload and processing endpoints
├── run.py                    start the local app
├── requirements.txt
├── timeweave/
│   ├── core.py               foreground extraction, optimizer and compositor
│   ├── __main__.py           CLI runner
│   └── __init__.py
├── web/
│   ├── index.html            complete interactive interface
│   ├── style.css
│   └── app.js
├── assets/
│   └── demo_runner.mp4      original H.264 synthetic sample
├── generate_demo.py         recreate sample (ffmpeg preferred)
├── scripts/
│   ├── benchmark_demo.py    baseline/optimizer comparison
│   └── evaluate_davis.py    official-DAVIS annotation adapter
├── tests/
│   ├── test_core.py
│   └── test_api.py
├── docs/
│   ├── REPORT_DRAFT.md
│   ├── PROPOSAL.md
│   └── PRESENTATION_OUTLINE.md
└── outputs/
    ├── demo/               precomputed downloadable example images and timestamp maps
    ├── demo_benchmark.csv
    └── demo_comparison.png
```

## 7. Scope and limitations

- **Mode A only.** Dominant moving subject, no general multi-person scene synopsis.
- **Stationary camera**, or very small camera jitter. No general camera registration implemented.
- Foreground masks may contain shadows or omit a subject; complex occlusions are not reconstructed.
- The renderer uses an ordinary 2D background and compositing, not a 3D model or a generative image model.
- Optimizer is deterministic and locally searches candidate combinations, not a guaranteed global optimum.
- The demo includes an intentionally easy scenario. Claims of real-world superiority require testing multiple DAVIS videos or user videos and conducting preference studies.
- Video uploads and results are stored **only on your computer** under `outputs/<jobid>/` while the local server is running. Use Clear to delete an output job, or delete `outputs/` entries manually. No analytics or cloud API is used (the page optionally tries to load web fonts, but falls back to system fonts offline).
- Browser interaction was implemented and the API was tested automatically; some locked-down environments can block automated browser navigation. Manual visual QA on your own browser is still recommended.

## 8. Team roles and final submission

Suggested 4-person division: (1) segmentation and data curation, (2) selection objective/optimization, (3) compositing and artifact handling, (4) frontend, user study and evaluation. Everyone should understand all parts.

For the course, see `docs/PROPOSAL.md`, `docs/REPORT_DRAFT.md`, and `docs/PRESENTATION_OUTLINE.md`. These are **drafts and honest sample results**; they are not a substitute for real-data experiments or your team's final written analysis. For best presentation quality, collect 6–10 varied clips and compare final images side by side.

## 9. Prior work and inspiration

- UC Berkeley CS180/280A Fall 2026 **Sequence Models** lecture: video textures / frame transitions (the class material supplied by the user).
- Schödl et al., *Video Textures*, SIGGRAPH 2000 (temporal loops; different output goal).
- Rav-Acha et al., *Making a Long Video Short: Dynamic Video Synopsis*, CVPR 2006 (related multi-time compositing).
- Video volume / slit-scan and chronophotography: temporal photography precedents.
- Official [DAVIS 2017](https://davischallenge.org/davis2017/code.html) for annotated video data.
- OpenCV's [background subtraction tutorial](https://docs.opencv.org/4.x/d1/dc5/tutorial_background_subtraction.html) for classical motion segmentation.

**Originality claim:** We implement a narrow, interpretable, user-controlled aesthetic selection heuristic for one-subject action stories and a local interactive experience. We do **not** claim invention of image compositing, video synopsis, temporal montage, background subtraction, or human pose tracking.
