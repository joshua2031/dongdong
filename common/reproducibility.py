"""Reproducibility helpers shared by fresh and resumed training runs."""

import random

import numpy as np
import torch


def seed_everything(seed):
    """Seed user-space RNGs and request deterministic CUDA kernels when available."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "use_deterministic_algorithms"):
        try:
            # Warn rather than abort the multi-day run if an uncommon operation
            # has no deterministic CUDA implementation on the installed version.
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:  # older PyTorch without warn_only
            torch.use_deterministic_algorithms(True)


def capture_rng_state():
    """Capture every RNG state required for epoch-boundary resume."""
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state):
    """Restore a state produced by :func:`capture_rng_state`."""
    if not state:
        return False
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    cuda_state = state.get("torch_cuda")
    if cuda_state is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([item.cpu() for item in cuda_state])
    return True
