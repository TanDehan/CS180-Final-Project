# Time Weaving: Selecting a Motion Story in a Single Photograph

*Workshop-style report draft — fill in real-data results and your team's names before submission.*

## Abstract

We present Time Weaving, a local CPU-first system that summarizes a short, mostly static-camera video of a moving subject as a single photograph. Existing chronophotography and video synopsis methods demonstrate the aesthetic potential of temporal composites. We explore a narrow, interpretable selection objective intended to preserve subject shape while balancing visual spacing and temporal coverage. Our software computes candidate foreground masks, uses greedy selection with local refinement, and composites the chosen poses against a temporal-median background. An interactive website supports upload, adjustable pose count and style, fixed-interval comparisons, and click-to-timestamp exploration. Initial synthetic experiments demonstrate feasibility, but reliable evaluation on annotated real-world video remains to be completed.

## 1. Introduction and related work

Conventional photography captures an instant; conventional video plays events over time. Motion-story photography combines multiple events into one canvas, potentially communicating an action more clearly than a frame. Historical chronophotography, slit-scan techniques, and video synopsis illustrate related ideas. The course lecture on video textures considers repeated temporal transitions and synthesized video loops. Our application instead selects K action instances and generates one static image. Prior video-synopsis work has already introduced simultaneous event compositing; our contribution is a narrow aesthetic objective and an understandable interaction around one dominant moving subject.

## 2. Method

**Input.** Short video frames I(t), sampled to at most 120 at width at most 640 pixels. Assume approximately fixed camera, single salient foreground subject. No GPU required.

**Segmentation.** Approximate background B(x,y) by the temporal median of sampled RGB frames. Change maps are thresholded, morphologically cleaned, and reduced to the dominant connected component. When testing DAVIS 2017, we instead supply the ground-truth object mask to isolate the selection objective from segmentation error. This baseline is not robust to arbitrary moving cameras.

**Candidates.** Each valid mask is associated with time t_i, centroid c_i, image sharpness, mask-area stability, and edge clipping penalty. Candidate quality q_i is a normalized mixture of these signals.

**Selection.** Choose K distinct indices S by maximizing:

    Q(S) = w_q mean(q_i)
         + w_d mean(min(||c_i-c_j||/0.48,1))
         + w_s (max(t_i)-min(t_i))/T
         + w_t min_gap(S)/(T/(K-1))
         - w_o mean(IoU(M_i,M_j)).

The exact code uses pairwise silhouette IoU and centroid distances on resized masks, weights depending on style, a greedy initializer, and three rounds of single-index swaps. Optimization is heuristic and can return a local optimum. Fixed-interval selection is a baseline with the same number of moments, foreground extraction, and compositor.

**Compositing.** Selected masks in chronological order are feathered (~1 px) and layered over the estimated background. A separate per-pixel ID map records the most recently composited subject, enabling clicks in the webpage to seek the original video timestamp.

## 3. Evaluation design

**Baseline:** uniform spacing across eligible foreground frames. **Proposed method:** optimized selection; same masks and compositing for fair comparison. Measure mean foreground overlap (a coverage-conflict proxy), mean centroid distance (spatial diversity), selected temporal span, edge clipping and subjective quality. We will add a viewer preference study with side-by-side images from at least 6–10 diverse videos. For DAVIS clips, compare the automatic masks with annotations using IoU and report selection performance with official masks separately.

### Reproducible synthetic prototype (NOT real DAVIS data)

The bundled programmatically constructed six-second runner video deliberately includes uneven motion and repeated positions, which create a weakness for equal-interval sampling. At K=5, using the final browser-compatible encoded sample:

| Style | Uniform mean overlap | Optimized mean overlap | Interpretation |
| --- | ---: | ---: | --- |
| Clean | 5.93% | 0.08% | Strong penalty on overlapping silhouettes |
| Balanced | 5.93% | 0.00% | No measured overlap in selected sample poses |
| Dynamic | 5.93% | 1.33% | Permits some overlaps to favor movement diversity |

Values are *rounded outputs of the included code on a single synthetic clip*. They are not measured on user videos, not perceptual scores, and not evidence of statistically significant improvements. Different codec encodings or frames can change thresholded masks and these values. Run `python scripts/benchmark_demo.py` to regenerate the CSV. Include the `outputs/demo/*.png` illustrations in the report.

### Real-world results — TO BE COMPLETED

Do not fill this with invented DAVIS numbers. Download DAVIS 2017, select steady-camera sequences, run `scripts/evaluate_davis.py`, and produce a table of overlap, spread, and reader preference. Also report failure examples: moving camera, object stops in same position for long periods, ghosted median background, hard shadows, and foreground/background similarity.

## 4. Limitations, conclusion, and next steps

The project demonstrates a simple, explainable way to compose one action into a static narrative image on a laptop. No person identity tracking, general moving-camera alignment, or neural matting is provided. The aesthetic objective trades off overlap and moment diversity rather than modeling human attention directly. Future work may add automatically calibrated segmentation, subject-wise temporal identities, dynamic backgrounds, and content-aware composition templates. The key unanswered question is whether viewers consistently prefer optimized selections over fixed intervals on independent real-world clips.

## References to verify and format before submitting

1. Schödl et al. Video Textures. SIGGRAPH 2000.
2. Rav-Acha et al. Making a Long Video Short: Dynamic Video Synopsis. CVPR 2006.
3. Perazzi et al. A Benchmark Dataset and Evaluation Methodology for Video Object Segmentation. CVPR 2016 (DAVIS 2016); Pont-Tuset et al., The 2017 DAVIS Challenge on Video Object Segmentation (DAVIS 2017).
4. UC Berkeley CS180/280A Fall 2026 Sequence Models lecture (course material).

*All authors must review this draft, verify each claim and citation, and replace placeholder results with their actual experiments before submission.*
