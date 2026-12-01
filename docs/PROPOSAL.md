# CS180/280A Proposal — Time Weaving: Motion-Aware Storytelling in One Photograph

## Pitch

Videos show us actions unfolding moment after moment, while photographs preserve only a single instant. We propose **Time Weaving**, a tool that combines several meaningful moments from a short video into one photograph. A runner, dancer, or animal appears in multiple positions against a common background, revealing its entire movement as a visual story. Rather than choosing evenly spaced frames, we will investigate how to automatically choose a small number of distinctive moments that form a clean, memorable composition.

Our starting point is classical background subtraction: from a fixed-camera video, we estimate a static background and isolate the dominant moving subject. We then score candidate moments by clarity and evaluate how different selections overlap and distribute across space and time. Our proposed method greedily selects moments and improves them through local search, balancing motion diversity, collision avoidance, temporal coverage and image quality. Finally, we composite each selected silhouette into a single image with boundary feathering. A local website lets users adjust the number of moments, change composition style, compare the result to fixed-interval sampling, and click a subject to view its source timestamp.

The project is computationally modest enough to run on a laptop. We have constructed a synthetic 6-second motion sequence and verified the baseline and optimized pipelines end-to-end. Synthetic data establishes initial feasibility but does not test generalization. Next, we will evaluate on annotated videos from DAVIS 2017, testing whether optimization improves appearance across different subjects and motions. We will also conduct pairwise preference comparisons rather than treating overlap reduction alone as success.

## Feasibility and risk

- **Assets:** Laptop, Python/OpenCV, videos; no external equipment or GPU.
- **Main risks:** segmentation artifacts, non-stationary backgrounds, poor subject diversity, unfavorable aesthetic tradeoffs.
- **Mitigation:** Restrict Mode A to one dominant subject and a fixed camera. Start with the DAVIS annotations to isolate the moment-selection problem from mask quality.
- **Next minimal experiment:** Compare equal-time and optimized five-moment composites on 3 real annotated sequences, inspect failures, and revise the objective.

## Proposed visuals for the full proposal

1. Input frame strip with six timestamps and foreground masks.
2. Equal-interval versus optimized composites.
3. An ablation plot across K=3,5,7 showing mean overlap and pose dispersion.
4. A screenshot of the interactive website and the click-to-timestamp experience.

## Relationship to prior work

Chronophotography, video synopsis, and video textures are well established. The Berkeley CS180 Sequence Models lecture covers video textures. This project differs in **output** (one still photograph), **scope** (single-subject action visualization), and **specific investigation** (the effect of aesthetic timestamp-selection objectives). The method may be an incremental engineering and artistic contribution, not a novel general video understanding algorithm.
