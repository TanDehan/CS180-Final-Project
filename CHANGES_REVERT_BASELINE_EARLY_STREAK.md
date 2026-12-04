# Revert to No Subject Tracking + earlier superspeed streak

**Baseline:** `CS180_Time_Weaving_No_Subject_Follow.zip` (not the later two-person protection, mask, border, or background changes).

Only the following behavior is ported from the later early-streak version:

- Superspeed samples provisional motion masks before the person model confirms a subject;
- a streak from the same subject is preserved when confirmation locks on;
- large limb-silhouette changes can trigger a soft ribbon even if the body's center stays still (e.g., a punch).

Files changed relative to the baseline: `timeweave/effects.py`, `timeweave/video.py`, and two added regression tests in `tests/test_effects.py`. No other original project files were altered.

**Unchanged:** activation rendering and silhouette layering; lime/mint background palette; natural-color live subject; fixed center digital zoom (no camera-follow tracking); superspeed original timing and colors; dual-output interface; Photo Studio.

To run tests: `python -m pytest tests/test_effects.py tests/test_core.py tests/test_dual_outputs.py -q` from the repository root, in a Python 3.12 environment with project dependencies.
