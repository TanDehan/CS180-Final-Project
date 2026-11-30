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
