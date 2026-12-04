# Activation: original-color live subject (December 2026)

The moving subject is no longer graded green or mint during Activation.

- `timeweave/effects.py`: The adaptive lime grade now targets **scenery only**, using the existing foreground mask to keep the live person’s skin, clothing, shading, and facial colors from the source frames. A lightly feathered mask prevents hard cutout edges. `lime_mint_grade` keeps its original name for import compatibility.
- `timeweave/video.py`: After the colored persistent afterimages are drawn, foreground protection restores the **original video frame** over the effect; the previous implementation restored the mint-graded frame instead.
- The afterimages **still progress from green to teal/blue**, and the subject-following zoom and slow-motion effect are unchanged.
- Superspeed remains original-color and original-speed with its single blurred streak. Photo Studio is unchanged.
- Updated documentation and tests to assert natural face/clothing colors even when a colored echo passes behind the live subject.

To apply, use the whole updated project ZIP, then restart the running local server with `python run.py` and generate a **new** result. Previously rendered MP4s will not change.
