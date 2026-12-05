# Activation at normal speed — green grade retained

Baseline: **CS180_Time_Weaving_No_Subject_Follow_Early_Streak.zip**.

- Removed FFmpeg retiming/interpolation and 0.5× audio processing from the activation render path.
- Both outputs now use the exact original input for decoding and audio, so rendered duration matches the source (up to the application’s 25-second limit).
- Activation keeps the existing middle-window effect with smooth lime-green background-grade ramps, the live subject in natural colors, persistent textured afterimages, and fixed 1.12× center zoom.
- Superspeed keeps the original-color single early-onset streak and end contraction.
- Photo Studio unchanged.
- Updated the video page, process inspector, README and regression tests to reflect normal-speed activation.
- To adjust the **green hue**, edit `SHADOW`, `DARK_GREEN`, `LIME` (currently `#2DFF3B`) and the `0.67` midtone stop inside `lime_mint_grade()` in `timeweave/effects.py`.
- To adjust **effect timing**, change the `0.15` and `0.85` fractions in `timeweave/activation.py` (`activation_window`).
