# Time Weaving | Motion Story

Time Weaving is a local computer vision project for turning a short video of one moving subject into a motion trail video or a single photograph. The **Motion Trail Video** studio generates **two downloadable MP4 outputs from a single upload**: **Activation** creates a half-speed video with persistent, detailed colored copies of distinct poses, a lime/mint split-toned scene, and a 1.12× subject-follow camera crop; **Superspeed** preserves original colors and playback timing, drawing only one diffused streak along the path that contracts inward at the end. Each result has its own interactive processing breakdown and frame inspector. The **Photo Studio** produces a PNG that combines selected moments and lets you compare them with evenly spaced poses.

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

In **Independent World**, click the person to track and enter separate playback speeds for activation. The actor accepts **0.25×–4×** and the scenery accepts **0×–1×**, including decimal values. For example, **2× actor / 0.1× scenery** plays the selected action in half the time while the rest of the scene advances one tenth of a source second per output second. Set scenery to **0** to freeze it. The soundtrack follows the actor’s timing.

1. Upload an original video or choose **Use sample runner**. Select **Trail subject**, **Extraction model**, and the pose-sampling detail level (2–16).
2. Press **Generate both videos**. The server produces **two independent results from the same original upload**, not two variations of a retimed output:
   - **Activation (`activation.mp4`):** the middle section slows to half speed; lime/mint grading separates background and live subject. Detailed, tinted afterimages persist throughout activation, and a 1.12× virtual camera follows the subject.
   - **Superspeed (`superspeed.mp4`):** the original frame timing, natural scene colors, and original audio (when present) are retained. Only **one soft, directional streak** made from the subject's original colors is drawn along the path, with no identifiable copied faces, hands, or limbs. The streak accelerates inward and contracts at the end. **No slow motion or camera-follow zoom.**
3. The page shows **two players and two separate Download MP4 buttons**, plus a frame-inspection button for each result. The server terminal announces rendering stages **1/2** and **2/2**. Processing of the two versions is sequential; choosing SAM means its model is run once per output, which can be slow on a CPU.

**Speed note:** Activation's FFmpeg interpolation now defaults to the fast `blend` method, rather than CPU-intensive motion-compensated `mci`. If higher-quality optical-flow interpolation is worth the additional computation, set `TIMEWEAVE_INTERPOLATION=mci` before launching. Use `TIMEWEAVE_INTERPOLATION=dup` for the fastest, less-smooth frame duplication. A CUDA-enabled PyTorch install accelerates SAM, but does not accelerate this FFmpeg filter.

The renderer estimates camera motion using Lucas–Kanade feature tracking and a RANSAC similarity transform. A pixel-wise median of aligned frames estimates the background. Strong and weak motion thresholds locate the subject, while a brightness and color comparison suppresses likely shadows. The selected extraction method refines the cutout.

In Activation, the renderer captures a distinct pose only when sufficient shape/position changes have occurred and enough time has passed, retaining original RGB textures and their own green-to-blue tint. Saved poses stay anchored as they accumulate. In the final part of activation (up to 0.8 seconds), capture stops and the poses travel toward the live subject. They hold their opacity and contract behind the subject as they arrive. The activation look is composited before restoring a separately mint-graded live subject, then the final composite is cropped around a smoothed tracked center. A slight zoom cannot reveal scenery beyond the source frame, so the missing margins are edge-extended when the actor reaches an edge. In Superspeed, the renderer uses moving-subject color samples to draw and blur a single world-aligned ribbon; it never uses distinct full-body pose silhouettes. At the end, the ribbon contracts toward the live subject while the underlying footage remains unchanged. A peak afterimage count is only relevant to Activation.

### Output files and API

Under `outputs/<job_id>/`, the two video files are `activation.mp4` and `superspeed.mp4`; their inspection videos are `activation_stages.mp4` and `superspeed_stages.mp4`. In API requests use `output_mode=both`. The response includes `outputs.activation` and `outputs.superspeed`, each with its own `video`, `duration`, `fps`, and `inspection` data. `output_mode=activation` and `output_mode=video` are still accepted for single-output API clients. `output_mode=photo` is unchanged.

### Inspect the render

- **How your motion trail was made** shows six synchronized stages from the rendered upload. Scrub the shared timeline to compare the source frame, aligned background, motion mask, subject cutout, afterimages, and final composite. Expand a method note to see how that stage works. The cutout note describes the extraction method used and the status of the displayed frame. The final composite stage shows the follow-camera crop only in Activation; extraction stages remain in original image coordinates.
- **Inspect this frame** opens the detailed nine-stage inspector at the current preview time. It includes the person probability or SAM mask, live protection mask, and protection overlay. Zoom in or select an afterimage timestamp to inspect the pose that produced it. Both views use the output timeline, including half-speed sections.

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
