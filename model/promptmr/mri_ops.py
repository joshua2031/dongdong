"""MRI ops for PromptMR+, mapped onto dongdong's existing ``fastmri`` package.

PromptMR+ upstream imports these from its own ``mri_utils`` package. Here we
re-export the identical Facebook/NYU fastMRI ops that already live in
``fastmri`` (MIT) and add the two adjacent-slice-aware coil operators
(``sens_expand`` / ``sens_reduce``) that PromptMR needs.

Ported from hellopipu/PromptMR-plus ``mri_utils/coil_combine.py``.
"""

import torch

from fastmri import (  # noqa: F401  (re-exported for the PromptMR modules)
    fft2c,
    ifft2c,
    rss,
    rss_complex,
    complex_abs,
    complex_conj,
    complex_mul,
)


def sens_expand(x: torch.Tensor, sens_maps: torch.Tensor, num_adj_slices: int = 1) -> torch.Tensor:
    """Coil expand with sensitivity maps (adjacent-slice aware)."""
    _, c, _, _, _ = sens_maps.shape
    return fft2c(complex_mul(x.repeat_interleave(c // num_adj_slices, dim=1), sens_maps))


def sens_reduce(x: torch.Tensor, sens_maps: torch.Tensor, num_adj_slices: int = 1) -> torch.Tensor:
    """Coil combine with sensitivity maps (adjacent-slice aware)."""
    b, c, h, w, _ = x.shape
    x = ifft2c(x)
    x = complex_mul(x, complex_conj(sens_maps))
    return x.view(b, num_adj_slices, c // num_adj_slices, h, w, 2).sum(dim=2, keepdim=False)
