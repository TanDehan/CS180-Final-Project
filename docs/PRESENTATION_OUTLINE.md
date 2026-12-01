# Time Weaving — Five-minute presentation outline

1. **Hook (40 s):** One static image containing several moments from one video. Show motion-story result first, then reveal the source video. Distinguish it from a collage.
2. **Problem (35 s):** Equal-time sampling often selects redundant/overlapping poses; the photograph gets cluttered. Show the fixed-interval baseline.
3. **Method (65 s):** Five pipeline boxes: extract frames → foreground masks → candidate timestamps → optimize for coverage/diversity/quality → compose. Briefly explain mask IoU and centroid spacing.
4. **Demo (55 s):** Open the live website, change number of moments and composition style, toggle fixed vs optimized, click a cutout and seek source timestamp, download PNG.
5. **Results (50 s):** Show the honest *synthetic* comparison and (after you run it) real DAVIS examples with failure cases. Never present synthetic results as official benchmark measurements.
6. **Discussion (35 s):** Stationary camera, single subject, mask-quality limitations, aesthetic tradeoffs. What's next: more backgrounds/motions and user preference studies.

Recommended screenshots: outputs/demo/optimized.png, outputs/demo/uniform.png, outputs/demo_comparison.png. Add real DAVIS results after running the evaluation adapter.
