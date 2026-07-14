"""Single source of truth for the challenge scoring metrics.

The scoring core lives in ``utils/common/metrics.py`` because that is the
file the organiser re-runs unchanged alongside the fixed ``recon_eval.py``
harness. This module simply re-exports it so training/validation code can
``from common.metrics import ...`` and score with the *exact* same code
used on the leaderboard (SSIM_full = foreground-masked SSIM, SSIM_bbox =
per-lesion-box SSIM).

Do NOT copy the implementation back here — keeping one copy guarantees the
self-evaluation and the leaderboard never drift apart.
"""

from utils.common.metrics import (  # noqa: F401
    SSIM,
    foreground_mask,
    ssim_bbox,
    ssim_full,
)
