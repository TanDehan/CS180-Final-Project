# Time Weaving | Motion Story

Time Weaving is a local computer vision project inspired by the Sandevistan effect in *Cyberpunk: Edgerunners*. It transforms ordinary video into a sequence where a selected subject moves independently of a slowed environment, leaving persistent blue afterimages that collapse into a flash before a superspeed replay returns the scene to normal playback.

The project began as automated chronophotography: selecting representative poses from a video and compositing them into a single motion-story image. It now includes two interactive studios:

- **Motion Trail Video:** generates a complete Sandevistan-inspired video, with adjustable speeds, adaptive ghost selection, optional automatic speed recommendations, separate effect exports and processing diagnostics.
- **Photo Studio:** generates a still-image composition and compares optimized moment selection with fixed-interval sampling.

Our contribution is the integration of subject tracking, background reconstruction, independent temporal sampling, adaptive pose selection and occlusion-aware compositing into a semi-automated workflow. Unlike a conventional editing workflow that requires configuring masks, duplicated layers and timing individually, the user selects the subject and a few parameters; the application handles the effect sequence. We do not claim to invent the individual computer vision algorithms or outperform professional visual effects tools.

## Current version (v6.6)

| Feature | Behavior |
| --- | --- |
| Primary subject | Required, selected using points and tracked with SAM 2.1 Tiny |
| Secondary object | Optional; tracked separately for occlusion protection and follows the world speed during activation |
| Speed selection | Manual controls or optional Auto-tune recommendations (experimental) |
| Afterimages | Adaptive, persistent, textured blue/cyan poses; up to 24 |
| Activation look | Green environment with the live primary subject kept visually distinct |
| Deactivation | Ghost collapse, flash, accelerated replay, normal outro |
| Superspeed mode | Full video (default) or Primary only (experimental) |
| Output | Combined video, ghost activation, superspeed replay, or both effects as separate files |
| Diagnostics | Synchronized processing stages, detailed frame inspector and a two-timeline video without ghosts |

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

Download the SAM 2.1 Tiny checkpoint before rendering video:

```sh
python -c "from pathlib import Path; Path('models').mkdir(exist_ok=True)"
curl -fL https://huggingface.co/facebook/sam2.1-hiera-tiny/resolve/main/sam2.1_hiera_tiny.pt -o models/sam2.1_hiera_tiny.pt
```

Use `curl.exe` for the download in PowerShell. CPU renders can take several minutes. Set `TIMEWEAVE_SAM_CHECKPOINT` if the checkpoint is stored elsewhere.

Open [Motion Trail Video](http://127.0.0.1:8000/) and upload an original clip, or select **Use sample runner** if the bundled sample is available. Choose **Photo studio** in the header to open the still-image workflow.

If port 8000 is occupied, run `python -m uvicorn server:app --host 127.0.0.1 --port 8001` and open [the app on port 8001](http://127.0.0.1:8001/).

## Motion Trail Video

### Generate a video

1. Upload an original video or load the sample runner. Choose a selection frame near the start of the action.
2. Click **Primary subject (+)** and place one or more points on the subject receiving the effect. Optionally choose **Secondary object (optional) (−)** and mark another object, such as a second person or a ball. Ordinary clicks add points in either mode (up to 16 total); no Shift key is needed. Changing the selection frame clears the points.
3. Use **Preview masks** to check the selection. **Clear secondary** removes only the optional object; **Clear all** resets both.
4. Set the speeds manually or click **Auto-tune speeds (experimental)**. Choose the maximum number of afterimages and the superspeed mode.
5. Choose an output option and press **Generate video**. Download the result or open its processing breakdown and frame inspector.

The optional secondary object is not required for rendering. Its purpose is to help protect another moving object during compositing, rather than grant it a separate Sandevistan effect.

### Motion settings

| Control | Range | Default | Purpose |
| --- | --- | --- | --- |
| Primary subject speed | 0.25×–4× | 1× | Playback rate of the selected subject during activation |
| World speed | 0×–1× | 0.1× | Playback rate of the environment and optional secondary object; 0× freezes the world |
| Superspeed replay | 1.5×–6× | 3× | Target average replay speed after the flash |
| Maximum afterimages | 2–24 | 24 | Upper bound, not a guaranteed number of ghosts |

At the default speeds, the primary subject moves ten times faster **relative to the world**, while its source motion remains at normal speed. The superspeed setting is a target average, not a constant instantaneous playback rate. Available frames and the ease-out to 1× can affect the achieved speed; review the render summary.

**Auto-tune speeds (experimental).** The button estimates action length and tracks image features near the clicked primary-subject points using Lucas–Kanade optical flow. Median dense Farnebäck flow provides a coarse estimate of scene motion to subtract from the tracked displacement. The heuristic recommends a primary speed based mainly on action duration, limits acceleration for fast motion, sets world speed to one tenth of primary speed, and chooses a superspeed multiplier targeting a visible replay of approximately 0.9–1.4 seconds. It uses the scheduler to estimate replay duration. If point tracking is unreliable, it falls back to duration-based suggestions. This lightweight analysis does not run SAM, independently optimize background speed, or guarantee cinematic quality. All three recommendations remain editable. Automatic highlight boundaries may change after SAM tracking.

### Superspeed modes

| Mode | Behavior | Trade-off |
| --- | --- | --- |
| **Full video (stable)** | Replays the complete selected action using accelerated original frames, adds a primary-subject motion ribbon, then resumes the original outro. | Both the primary subject and world accelerate during replay; their original interactions, shadows and reflections remain consistent within each frame. The action may visibly replay. |
| **Primary only (experimental)** | Retimes the primary subject at superspeed while advancing the world at approximately 1× toward a shared endpoint. | May introduce occlusion, shadow and interaction mismatches. Falls back to full-video replay when tracking or reconstruction checks fail. |

Full video is the recommended default. The four-frame flash at 24 fps conceals the transition to the replay. Replay frames are scheduled separately after the flash so that the acceleration is visible rather than consumed by the transition. The scheduler dynamically adjusts the number of samples to action length and requested speed, targeting at least 0.25 seconds of replay when enough source frames exist, and eases back toward 1×.

### Output options

| Option | Downloadable result |
| --- | --- |
| Combined Sandevistan (default) | `trail.mp4` — normal lead-in, activation, collapse, flash, superspeed and normal outro |
| Ghost activation only | `ghost_activation.mp4` — lead-in, activation, collapse and flash |
| Superspeed only | `superspeed.mp4` — post-flash replay, without the normal outro |
| Both effects (separate videos) | Both segment files above, for optional external editing |

All output modes use the same combined render. Separate files are exported at the flash/replay boundary without repeating SAM tracking; the combined preview remains available for inspection. If the selected action is too short to generate replay frames, the application reports that the superspeed export is unavailable. Manual editing is optional, not required to create the combined effect.

### Advanced settings

- **SAM model resolution:** Fast (512 × 512) or Full resolution (1024 × 1024). These are internal segmentation resolutions, not output video dimensions.
- **World interpolation:** Optical flow (smooth) or Sampled frames (fast).
- **Clip length:** Full video (up to 25 seconds) or Automatic action highlight (approximately 5 seconds). Optional clip start/end values select a source range; the selection frame must lie within it.
- **Trim quiet ending:** Optionally removes up to 0.5 seconds of stationary outro.
- **Quick preview:** 360-pixel maximum dimension and up to 12 fps. Leave disabled for final exports (640-pixel maximum dimension and up to 24 fps in the selected-subject pipeline).

## Computer vision methodology

The following diagram describes the conceptual pipeline. Background alignment, interpolation and mask recovery are conditional: they are used when the scene and available observations require them.

```mermaid
flowchart TD
    A[Input video + subject selection] --> B[SAM 2.1 segmentation and tracking]
    B --> C[Background reconstruction]
    B --> D[Subject mask refinement]
    C --> C1[ORB / RANSAC homography / warping / temporal median / inpainting]
    D --> D1[Morphology / Lucas-Kanade / RANSAC affine alignment / temporal recovery]
    C1 --> E[Independent temporal sampling + Farneback optical flow]
    D1 --> E
    E --> F[Adaptive ghost selection: IoU, displacement, silhouette change]
    F --> G[Protected alpha compositing + color grading]
    G --> H[Ghost collapse + flash + superspeed replay]
    H --> I[Final video / separate exports]
```

### 1. Subject segmentation and tracking

SAM 2.1 Tiny uses the selected points to identify and propagate a primary-subject mask across frames. When a secondary object is selected, a separate object ID is tracked in the same pass. These masks identify visible subject pixels and support independent temporal sampling and protection of the secondary object. Without a secondary selection, the single-object tracking path is used.

Our initial background-subtraction approach worked for simple, stationary scenes but had difficulty distinguishing interacting subjects. Point-prompted SAM allows the user to identify the intended object rather than relying on the dominant moving component.

### 2. Background reconstruction

Moving the primary subject independently exposes scenery that was hidden in the original frame. We reconstruct a clean background plate from actual observations in other frames:

- Detect ORB features outside excluded foreground regions and match binary descriptors using Hamming distance and ratio filtering.
- Estimate a homography with RANSAC to reject inconsistent correspondences; check alignment quality before accepting the transformation.
- Warp neighboring frames into the target frame's coordinates. For an already aligned fixed-camera shot, skip unnecessary registration.
- Estimate hidden background pixels with a temporal median of valid observations. Search a wider range when local coverage is insufficient, and use Telea inpainting for small remaining holes.

The reconstructed plate is used to remove the primary subject from the slowed-world frame without duplicating its old position. Other objects should remain in the world layer. If reconstruction coverage is too low, the renderer can fall back to synchronized world timing rather than produce unreliable independent layers.

### 3. Occlusion-aware subject mask refinement

When a puncher's hand covers the primary subject, a visible-region segmentation mask may correctly omit the hidden pixels. Sampling the people at different timestamps can expose that missing region, creating a hole or a false limb. This is a temporal compositing problem, not necessarily a SAM prediction error.

We use morphological operations to propose small missing regions, Lucas–Kanade feature tracking and RANSAC-based affine estimation to align neighboring subject observations, and connected-component and appearance checks to accept only supported repair patches. The stabilized repair method limits recovered regions to at most 12% of the visible subject's mask area. A simpler recovery path also requires agreement between multiple aligned observations.

The renderer protects the secondary object at its world timestamp, the live primary subject and source-contact regions when painting ghosts. Strongly occluded candidates may be skipped when reliable recovery is not possible. The method mitigates occlusion artifacts but does not reconstruct arbitrary hidden body parts.

### 4. Independent temporal sampling

During activation, each layer samples the source on its own clock. In the ideal unclamped case, for elapsed output time `dt` after activation begins at `t0`:

```text
primary source time = t0 + primary_speed * dt
world source time   = t0 + world_speed   * dt
```

For example, at 1× primary and 0.1× world speed, two output seconds correspond to two seconds of primary-subject motion but only 0.2 seconds of world motion. The secondary object follows the world clock. Bidirectional Farnebäck optical flow interpolates intermediate world frames in smooth mode, with consistency checks to mitigate artifacts; sampled-frame mode is available for speed.

### 5. Adaptive ghost generation

Instead of saving a pose at every fixed interval, the renderer evaluates silhouette overlap, centroid displacement, shape change and the time since the previous capture. Intersection over Union (IoU) measures the overlap between two masks:

```text
IoU(A, B) = area(A intersect B) / area(A union B)
```

Candidates with IoU at or above 0.68 against either of the two most recent ghosts are rejected by the distinctness filter. The trail also filters poses with insufficient movement or unreliable occlusion. Accepted poses retain their textures and receive blue/cyan styling. They persist through activation, subject to visibility and occlusion, until the collapse. The maximum-afterimages setting caps the number of saved poses rather than forcing a fixed number of captures.

### 6. Compositing, collapse and superspeed

Protected alpha blending combines the reconstructed world, textured ghosts and live subjects. Feathered mask boundaries help reduce harsh cutout edges. A green color grade distinguishes the slowed world, while overlapping ghosts are assigned disjoint pixel ownership to reduce excessive color buildup. Secondary-object pixels are protected or restored where appropriate.

At deactivation, the ghosts converge toward the primary subject, followed by a brief dark-to-bright flash. The default superspeed stage uses intact original frames and a colored ribbon derived from the primary subject's trajectory. This preserves the relationships between people and their shadows during the replay. The scheduler returns the video to normal playback at the original action endpoint.

Earlier attempts at independent recovery produced floating hands and distorted limbs. Full-video replay deliberately trades independent superspeed control for scene consistency. Primary-only replay remains an experimental alternative.

### Inspect the render

- **How your motion trail was made:** Six synchronized processing stages show the source, reconstructed background, mask, subject cutout, afterimages and final composite. Expand the method notes and scrub the timeline to compare stages.
- **Inspect frame:** Detailed nine-stage inspection includes segmentation and protection masks, overlays, zoom and saved-pose timestamps.
- **Diagnostic: two timelines without afterimages:** Shows the independently timed layers without the ghost trail, helping isolate segmentation and compositing problems.
- **Render summary:** Reports actual and requested playback speeds, replay duration and warnings, including reconstruction and superspeed fallback conditions.

## Evaluation and limitations

We tested the combined effect and separate video exports on real punching and basketball-dodging footage using Auto-tune and Full video superspeed. These are qualitative examples of the workflow across different scenes; they do not establish that automatic tuning outperforms manually chosen speeds or that the method works for all videos.

| Challenge | Mitigation / remaining limitation |
| --- | --- |
| Overlapping subjects and missing limbs | Separate SAM tracking, conservative temporal repair and protected compositing reduce artifacts. Heavy occlusion can still leave holes, duplicated fragments or skipped ghost poses. |
| Moving camera | ORB/RANSAC alignment helps with gentle pans. Strong parallax or inadequate visible background can make reconstruction unreliable. |
| Shadows and reflections | Not explicitly decomposed into subject-associated layers. They may be inconsistent during independent retiming. |
| Superspeed synchronization | Full-video replay preserves real interactions but accelerates the entire scene and can visibly repeat the action. Primary-only replay is experimental. |
| Auto-tune | A conservative motion/duration heuristic; weak tracking triggers a duration-only fallback. Artistic quality remains subjective. |
| Small or fast-moving objects | Optional secondary-object tracking helps, but small objects and crossing trajectories may still cause segmentation or depth-ordering errors. |

Short clips with a steady camera, full-body framing, distinct motion paths and visible background generally work best. Future work includes shadow/reflection-aware layer decomposition, stronger occlusion handling, and controlled evaluations of adaptive versus fixed sampling and automatic versus manual speed settings.

## Photo Studio

Open **Photo studio** from the video page or go to [Photo Studio](http://127.0.0.1:8000/web/index.html). Upload a clip or choose **Try the sample motion**, select 2–10 moments and a composition style, then generate the image. Toggle between **Optimized** and **Fixed Interval**, use **Show Comparison** to view them side by side, and click a subject or timeline thumbnail to jump to the source timestamp. Download the PNG with **Download Postcard**.

Photo Studio is the original Mode A implementation. It estimates a static background with a temporal median and extracts the dominant foreground with thresholding, morphology, and connected components. The two selection methods share the same frames, masks, and compositor. The optimized selector uses a greedy pass and three rounds of local swaps to balance pose quality, spatial diversity, time coverage, minimum time gap, and pairwise silhouette overlap. **Clean** weighs overlap more heavily, **Dynamic** favors spatial diversity, and **Balanced** trades between them. The photo pipeline layers the selected cutouts over the background and writes a pixel-ID map to support clicks on the finished image. [Selection objective](docs/REPORT_DRAFT.md#2-method)

## Inputs and local files

- Recommended input: short original footage, ideally 5–15 seconds, with a clearly identifiable primary subject. Use a fixed camera for Photo Studio; the video studio supports steady shots and gentle pans when enough background remains visible.
- Upload limit: 120 MB. Accepted formats: MP4, MOV, AVI, MKV, WEBM and M4V. H.264 MP4 is recommended if a codec causes trouble.
- The selected-subject renderer processes up to 25 seconds, with a maximum working dimension of 640 pixels and up to 24 fps (or 360 pixels and 12 fps in Quick preview).
- Source audio, when present, is retimed with the primary-subject clock; the replay may be silent to avoid repeating action audio. Segment exports inherit the combined render's audio rather than remixing it independently.
- Uploads and generated files stay under `outputs/<job_id>/`. A successful rerender removes the previous job from the video interface. Download results you want to retain. Keep local model checkpoints, virtual environments, personal footage and generated outputs out of Git.

### Output files and API

The main video pipeline writes `trail.mp4`, `stages.mp4` and `layers_only.mp4` under `outputs/<job_id>/`, plus the requested separate MP4 segments.

| Endpoint | Purpose |
| --- | --- |
| `POST /api/subject-preview` | Preview selected subject masks |
| `POST /api/auto-tune` | Estimate speed settings from an uploaded clip and selection |
| `POST /api/process` | Render a video or photo |
| `POST /api/demo` | Render the bundled sample for legacy video/photo workflows |
| `DELETE /api/results/{job_id}` | Delete a local render job |

The current video interface sends `output_mode=activation`, `world_mode=independent`, `ending_mode=converge`, `extraction_model=sam_fast` (or `sam`), and the `subject_points`, `selection_time`, `actor_speed`, `world_speed`, `superspeed`, `superspeed_strategy` and `export_mode` fields. `superspeed_strategy` accepts `full` or `primary`; `export_mode` accepts `combined`, `ghost`, `speed` or `both`. The response includes the main `video`, `fps`, `duration`, `inspection` data and, if requested and available, `exports.ghost` and/or `exports.speed` with segment filenames and frame counts. The legacy `output_mode=both` is a different rendering path; it is not the current separate-export option. Photo Studio continues to use `output_mode=photo`.

See [FastAPI's interactive documentation](http://127.0.0.1:8000/docs) while the server is running for the full request schema.

## CLI, tests, and evaluation

Run these commands from the repository root in the activated environment. The sample-based commands require the original bundled assets and benchmark scripts. The first produces still-image output from the bundled six-second synthetic runner. The benchmark produces `outputs/demo_benchmark.csv` with overlap, pose spread, and coverage metrics across the three styles and several moment counts.

```sh
python -m timeweave assets/demo_runner.mp4 --output outputs/my_result --moments 5 --style balanced
python scripts/benchmark_demo.py
python -m pip install pytest httpx
python -m pytest tests -q
```

The synthetic runner has deliberately uneven movement. Its measurements illustrate how timestamp selection affects the composition. Viewer preferences and performance on real footage require separate evaluation. [Sample generator](generate_demo.py)

For the v6.6-specific speed recommendation, export and scheduler regression tests:

```sh
python -m pytest tests/test_optional_features.py tests/test_dynamic_superspeed_schedule.py tests/test_primary_superspeed.py -q
```

These tests cover scheduling and export behavior, including synthetic rendering; they are not a substitute for testing real SAM masks and evaluating visual quality.

### DAVIS 2017

Download the **TrainVal Images and Annotations at 480p** and extract the dataset so it contains matching `JPEGImages/480p/<sequence>/` and `Annotations/480p/<sequence>/` directories. Replace `sequence_name` with the sequence to evaluate. [DAVIS 2017 dataset and tools](https://davischallenge.org/davis2017/code.html)

```sh
python scripts/evaluate_davis.py --davis-root /path/to/DAVIS --sequence sequence_name --object-id 1 --moments 5 --style balanced --output outputs/davis_trial
```

The adapter selects one annotated object by palette ID. It uses the supplied masks for the composition comparison and separately measures IoU between the automatic photo masks and the annotations. It writes the two composites and `davis_mask_evaluation.json`. The included [report draft](docs/REPORT_DRAFT.md) records synthetic results and leaves real-data evaluation open.

## Project files

| Path | Contents |
| --- | --- |
| [`run.py`](run.py), [`server.py`](server.py) | Local server, uploads, mask previews, speed recommendations and rendering endpoints |
| [`timeweave/independent.py`](timeweave/independent.py) | Main independent-timeline renderer, clean plates, compositing and superspeed scheduling |
| [`timeweave/sam.py`](timeweave/sam.py) | SAM 2.1 subject tracking |
| [`timeweave/stabilized_cutout.py`](timeweave/stabilized_cutout.py) | Conservative temporal mask repair |
| [`timeweave/echo.py`](timeweave/echo.py), [`timeweave/effects.py`](timeweave/effects.py) | Adaptive afterimage selection and rendering effects |
| [`timeweave/autotune.py`](timeweave/autotune.py) | Optional motion/duration-based speed recommendations |
| [`timeweave/exports.py`](timeweave/exports.py) | Frame-aligned separate effect exports |
| [`timeweave/core.py`](timeweave/core.py) | Photo Studio composition and moment selection |
| [`web/`](web/) | Both studios, subject picker and processing inspector |
| [`assets/`](assets/) | Bundled sample footage (when available) |
| [`scripts/`](scripts/), [`tests/`](tests/) | Benchmarks, DAVIS adapter and automated tests |
| [`docs/`](docs/) | Course proposal, report draft and presentation outline |

## References and course material

**Visual effects and inspiration**

- *Cyberpunk: Edgerunners* — visual inspiration for persistent afterimages, slowed world and flash deactivation.
- [kevkinaeo, Sandevistan effect tutorial](https://www.instagram.com/reels/DUrmMqCkY-L/) — practical example cited in our original proposal.
- Adobe After Effects: [Echo and other time effects](https://helpx.adobe.com/after-effects/desktop/apply-effects-and-animation-presets/list-of-effects/time-effects.html) — a practical comparison for conventional VFX workflows using layer-based editing.

**Related research and algorithms**

- Lu et al., [*Layered Neural Rendering for Retiming People in Video*](https://retiming.github.io/) (SIGGRAPH Asia 2020) — independent person retiming and subject-associated shadows/reflections. Our method uses pretrained segmentation and classical vision operations rather than fitting a new neural rendering model to every clip.
- Schödl et al., *Video Textures* (SIGGRAPH 2000); Rav-Acha et al., *Making a Long Video Short: Dynamic Video Synopsis* (CVPR 2006); and chronophotography — related temporal composition techniques.
- Meta, [SAM 2](https://github.com/facebookresearch/sam2#video-prediction) — prompt-based video segmentation and tracking.
- [OpenCV documentation](https://docs.opencv.org/4.x/) — ORB, RANSAC homography and affine estimation, Lucas–Kanade and Farnebäck optical flow, morphology, connected components, warping and inpainting.
- [GrabCut](https://www.microsoft.com/en-us/research/publication/grabcut-interactive-foreground-extraction-using-iterated-graph-cuts/) and [Guided image filtering](https://people.csail.mit.edu/kaiming/publications/eccv10guidedfilter.pdf) — related foreground extraction and refinement techniques used in the earlier pipeline.