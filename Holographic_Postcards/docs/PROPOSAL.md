# Holographic Postcards: Artifact-Aware Motion for a Single Photograph

## Initial proposal (CS180/280A, Fall 2026)

Photos show only one frozen viewpoint, although the world they depict has depth. We want to make photographs feel like tiny interactive three-dimensional worlds: when a viewer drags a cursor sideways, nearby objects should move more than distant objects. Existing single-photo 3D effects can show obvious stretching and empty regions when the virtual camera moves too far. Our central idea is simple: rather than always moving a fixed distance, **automatically choose the most dramatic camera movement that is still visually convincing**.

Our prototype estimates image depth with a pretrained model or reads supplied depth/disparity for controlled experiments. We use it to reproject a photo into nearby viewpoints, detect areas newly exposed by camera movement, and estimate the risk of artifacts near object boundaries. We then optimize a smooth, back-and-forth path that maximizes parallax subject to artifact budgets. Our main investigation is whether limiting movement based on the scene makes animated photos more natural than a fixed movement applied to every image.

For testing we will use the public **Middlebury 2014 stereo dataset**, which provides calibrated left/right photographs and ground-truth disparity. These extra measurements allow us to inspect our reprojected views and measure reconstruction errors. To test the full single-image use case we will also run a pretrained monocular depth model on left images alone, without using the supplied disparity as input. We will compare fixed and adaptive camera paths on parallax strength, missing-region coverage, depth-boundary defects, and viewer preference. We will build a browser gallery showing paired animations, depth maps, and inspection views.

The core rendering pipeline is tractable in Python and the gallery can run without a GPU. The main technical risk is hallucinating background content that is truly hidden in one photograph, so we limit the camera displacement and treat filled regions as approximate. The smallest validating experiment is one scene rendered under a fixed motion path and one artifact-aware path, with measured missing-region rates. We will expand only after this first test works.

## Suggested figures (two visual pages)

1. Pipeline: RGB + estimated depth → forward splatting / hole mask → pose-quality curve → smooth loop.
2. RGB, depth/disparity, right-reference view, fixed-path peak render, optimized-path peak render, and marked missing pixels.
3. Graph of parallax and disocclusion versus camera motion across several scenes.

**Current implementation caveat:** this initial proposal describes the intended real-data experiment. The code has been tested with synthetic stereoscopic fixtures; the downloaded Middlebury benchmark has not yet been evaluated in this workspace.
