# Check-in and presentation plan

## First GSI check-in: November 13–24

Bring: working browser gallery, source code with unit tests, one scene's source image, disparity, fixed/optimized render, and the actual exported pose-score curve. Describe failure conditions: depth boundaries, unavailable occluded texture, and the fixed path violating constraints. **Do not claim Middlebury results until the official assets are downloaded and evaluated.**

Questions to ask the GSI: (1) Is constrained path selection substantial enough as the main human contribution? (2) Should we use more aggressive artifact budgets or evaluate fixed versus adaptive paths at equal parallax? (3) Is a user study necessary for CS180 vs. 280A expectations?

## Second GSI check-in: November 30–December 4

Bring: results from at least 3 Middlebury scenes after downloading; oracle vs. RGB-only depth ablation; masked hole images; PSNR and SSIM only at matching viewpoints; 2-3 failure cases. Include experimental settings and source provenance. If real-data tests fail, show the failures and isolate whether disparity, rendering, or inpainting is the cause.

## Five-minute presentation outline

- 0:00–0:35: Static photograph → animated parallax. The central challenge is artifacts when moving too far.
- 0:35–1:30: Depth/disparity prediction and forward-splat rendering with a visibility mask.
- 1:30–2:25: Artifact-aware path search. Show parallax vs holes and selected safe movement.
- 2:25–3:35: Side-by-side fixed vs adaptive animations; qualitative close-up and actual scene data provenance.
- 3:35–4:25: Quantitative results, same-pose reference evaluation, and relevant ablation.
- 4:25–5:00: Limitations, real-world applications, and final gallery link.

## Completion checklist

- [x] Renderer, z-buffer, inpainting, and pose candidate search implemented.
- [x] Standalone gallery built, baseline/optimized render loops exported.
- [x] Three synthetic integration-test scenes, automatic metrics, unit tests.
- [ ] Download and evaluate actual Middlebury training scenes.
- [ ] Run pretrained RGB-only depth inference on those scenes.
- [ ] Conduct blinded user preference study and record actual outcomes.
- [ ] Attend two GSI meetings with at least two team members.
- [ ] Collect final feedback and edit report with measured real-world results.
