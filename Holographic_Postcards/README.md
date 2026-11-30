# Holographic Postcards
### Artifact-aware camera trajectories for photographs with estimated depth

**Course:** UC Berkeley CS180/280A Fall 2026, final project · **Chosen specialization:** Option A, artifact-aware camera movement · **Chosen real-world evaluation data:** Middlebury 2014 Stereo Dataset.

This repository is a runnable research prototype. It includes the renderer, optimization, a standalone interactive gallery, synthetic integration tests, official Middlebury training-data downloader, an optional RGB-only Depth Anything V2 entry point, benchmark export, paper, and presentation. **Synthetic verification completed; Middlebury evaluation not executed in the creation workspace because external dataset downloads were unavailable.** No Middlebury metrics have been invented.

## Quick start: working demo (no download or pretrained weights)

From the project directory:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m hpostcards demo
python -m http.server 8000 --directory site
```

Open **http://localhost:8000** in a browser. Select a scene, play the animation, or drag across the images to scrub. The left panel shows a *fixed full-range camera path*; the right panel shows the *artifact-constrained path*.

The package includes a pre-rendered gallery for three **procedurally generated test scenes**, so you can run the web demo immediately without recomputing anything. These scenes are explicitly **not** Middlebury photographs.

## Official Middlebury 2014 evaluation

The [2014 Stereo Dataset](https://vision.middlebury.edu/stereo/data/scenes2014/) contains rectified left and right views, ground-truth disparity maps, and calibration. For example, the `Adirondack-perfect` folder includes `im0.png`, `im1.png`, `disp0.pfm`, and `calib.txt`.

With access to the internet:

```bash
python scripts/download_middlebury.py --scenes Adirondack Jadeplant Recycle
python -m hpostcards build --scenes \
    data/middlebury/Adirondack-perfect \
    data/middlebury/Jadeplant-perfect \
    data/middlebury/Recycle-perfect \
    --site site --width 700 --frames 25
python -m http.server 8000 --directory site
```

**Key scientific distinction:** The command above uses **Middlebury ground-truth disparity as input**. It is an *oracle-depth experiment*: it isolates renderer/camera-planner behavior, but does not demonstrate monocular depth estimation from RGB alone. The right view is used for **validation at the corresponding pose 1.0**. Never compare an optimized frame taken at pose 0.3 directly to a right image taken at pose 1.0 and claim superior reconstruction accuracy.

## Convert your own RGB photo (the complete single-image pathway)

Optional pretrained model dependencies and internet access are required:

```bash
python -m pip install -r requirements-optional.txt
python scripts/infer_rgb.py my_photo.jpg --output data/photos/my_photo
python -m hpostcards build --scenes data/photos/my_photo --site site
python -m http.server 8000 --directory site
```

This uses [Depth Anything V2 Small (Hugging Face)](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) for relative depth; the model is not bundled with this project. Output is rescaled to a **heuristic disparity range**, because single-image depth is not calibrated stereo disparity. RGB-only photo scenes do **not** have a ground-truth second view, so PSNR/SSIM are not reported for those scenes.

## Core method

1. **Input:** RGB image and source-aligned disparity. Repair invalid disparity pixels, preserving relative depth discontinuities. Disparity from an actual stereo rig is in pixels; model-predicted relative depth is normalized to plausible artistic parallax.
2. **Render:** For a camera offset `p`, forward-project pixel `(x,y)` to `(x-p*d(x,y), y)` and resolve overlaps with a near-surface z-buffer. Bilinear horizontal splats make subpixel positions smoother.
3. **Fill:** Open or newly exposed pixels in the rendered view are marked in a mask and filled with OpenCV Telea inpainting. This is a lightweight approximation; large disocclusions remain visually unreliable.
4. **Predict risk:** Build a projected occupancy mask for each candidate pose, estimate fraction of missing pixels, and estimate holes around high-gradient depth boundaries. Measure parallax as `|p| * (d90-d10)`.
5. **Optimize:** Evaluate a 21-point camera grid and select the highest-parallax candidate that satisfies both user-defined hole and edge-hole budgets. If no nonzero candidate is feasible, the safe fallback is the zero pose.
6. **Animate:** Use a cosine-eased, loopable out-and-back trajectory `p(t) = 0.5 * p_max * [1-cos(2*pi*t)]`. Export both optimized and fixed-baseline frames for a framework-free browser gallery.

### Optimization parameters

| CLI option | Default | Meaning |
|---|---:|---|
| `--hole-budget` | `0.04` | Max predicted missing-pixel fraction |
| `--edge-budget` | `0.21` | Max fraction of depth-edge pixels that are holes |
| `--fixed-amplitude` | `1.0` | Fixed baseline camera extent |
| `--max-amplitude` | `1.0` | Optimizer search maximum |
| `--width` | `700` | Maximum processed image width |
| `--frames` | `25` | Frames in each animation |

**This is constrained search, not a learned aesthetic score or a neural view-synthesis model.** The parallax/defect score in exported CSV is a diagnostic; the hard constraints, then maximum parallax, make the final selection.

## Experimental evaluation

The processed gallery generates `site/gallery.json` and `site/pose_scores.csv`. It reports:

- Fixed vs. optimized endpoint displacement, depth parallax, predicted missing-pixel fraction, and depth-edge hole fraction.
- At **pose 1.0 only**, image similarity to a real/synthetic paired right view: PSNR, SSIM, MAE, and MAE in initially covered pixels.
- Per-scene charts and example renders, including a missing-pixel visualization.

To fairly measure visual preference, run a blinded user evaluation with at least 10 participants viewing randomized animations and record preference, naturalness, and perceived depth. **No such user study has yet been performed.**

## Project organization

```
├── hpostcards/
│   ├── core.py          # calibrated disparity, z-buffer renderer, scoring, optimizer
│   ├── pipeline.py      # gallery export, fixed/optimized sequences, metrics
│   ├── synthetic.py     # procedurally generated stereo test fixtures
│   └── __main__.py      # CLI
├── scripts/
│   ├── download_middlebury.py   # fetch real scenes from official site
│   ├── infer_rgb.py             # optional pretrained monocular depth
│   └── export_video.py         # turn an exported sequence into MP4
├── data/demo/            # synthetic paired source/target + disparity
├── data/middlebury/      # empty until dataset download
├── site/                 # offline-served interactive comparison website
├── outputs/              # reports, preview chart, image, and video
├── docs/                 # proposal, paper source, check-in guidance
└── tests/                # pytest unit/integration tests
```

## Limitations and honest claims

- One left view plus disparity contains no true color values for occluded background; Telea completion synthesizes them and can fail.
- Predicted **relative** depth is not metric geometry or calibrated stereo disparity. The RGB-only output demonstrates stylized parallax, not metrically accurate novel-view synthesis.
- Actual Middlebury pair projection assumes calibrated **horizontal** movement. A full two-dimensional mouse-look or vertical stereo translation is outside this scoped implementation.
- The website scrubs **pre-rendered camera views** rather than recomputing an arbitrary 3D scene in WebGL. It is interactive but not a six-degree-of-freedom reconstruction.
- A shorter path can reduce predicted artifacts at the cost of less parallax. This is a tradeoff, not evidence of superior reconstruction at the same camera pose.
- The completed synthetic benchmark is for software testing; the official Middlebury real-scene results require running the provided commands on downloaded data.

## Primary references

- Middlebury 2014 Stereo Datasets: https://vision.middlebury.edu/stereo/data/scenes2014/
- Yang et al., Depth Anything V2, NeurIPS 2024: https://github.com/DepthAnything/Depth-Anything-V2
- Shih et al., 3D Photography using Context-Aware Layered Depth Inpainting, CVPR 2020: https://shihmengli.github.io/3D-Photo-Inpainting/
- OpenCV Telea inpainting: https://docs.opencv.org/4.x/df/d3d/tutorial_py_inpainting.html

## Academic reproducibility

Report exact data provenance, whether the depth input is oracle or predicted, pose scale, optimizer thresholds, and failure cases. Do not treat the synthetic test output as evidence that the system has been validated on the Middlebury benchmark.
