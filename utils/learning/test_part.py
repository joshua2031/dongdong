import inspect
import json
from collections import defaultdict

import h5py
import numpy as np
import torch

from common.utils import save_reconstructions
from data.load_data import create_data_loaders
from data.transforms import to_tensor
from model.promptmr.moe import FORMAT as PROMPTMR_MOE_FORMAT
from model.promptmr.moe import PromptMRAccelerationMoE
from model.registry import build_model

# ---------------------------------------------------------------------------
# Team-editable reconstruction contract.
# recon_eval.py (the fixed timing harness) only calls the three functions
# below. This implementation feeds `kspace` + `mask` to the dongdong model
# registry while keeping recon_eval.py unchanged.
# ---------------------------------------------------------------------------
INPUT_KIND = "kspace"


def _torch_load(path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _load_annotations(attrs):
    annotations = attrs.get("annotations", "{}")
    if isinstance(annotations, bytes):
        annotations = annotations.decode("utf-8")
    if hasattr(annotations, "item"):
        annotations = annotations.item()
    if isinstance(annotations, dict):
        return annotations
    if not annotations:
        return {}
    return json.loads(annotations)


def _build_bbox_masks(annotations, num_slices, shape):
    masks = np.zeros((num_slices, shape[0], shape[1]), dtype=np.float32)
    height, width = shape

    for slice_key, boxes in annotations.items():
        slice_idx = int(slice_key)
        if slice_idx < 0 or slice_idx >= num_slices:
            continue
        for box in boxes:
            x0 = max(0, int(np.floor(float(box.get("x", 0)))))
            y0 = max(0, int(np.floor(float(box.get("y", 0)))))
            x1 = min(width, int(np.ceil(float(box.get("x", 0)) + float(box.get("width", 0)))))
            y1 = min(height, int(np.ceil(float(box.get("y", 0)) + float(box.get("height", 0)))))
            if x1 > x0 and y1 > y0:
                masks[slice_idx, y0:y1, x0:x1] = 1.0

    return masks


def _accepts_bbox_mask(model):
    cached = getattr(model, "_accepts_bbox_mask", None)
    if cached is not None:
        return cached
    if getattr(model, "uses_bbox_mask", False):
        return True
    try:
        parameters = inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return False
    return "bbox_mask" in parameters


def load_model(args, device):
    checkpoint = _torch_load(args.exp_dir / "best_model.pt", map_location="cpu")
    saved_args = checkpoint.get("args")
    if saved_args is not None:
        for name in (
            "model",
            "e2e_varnet_variant",
            "cascade",
            "chans",
            "sens_chans",
            "moe_acc_threshold",
            "use_checkpoint",
            "acc4_cascade",
            "acc4_chans",
            "acc8_cascade",
            "acc8_chans",
            # Feature VarNet hyperparameters. The implementation is feature-only:
            # no Feature-Image cascades and no block-wise attention.
            "fv_cascades",
            "fv_feature_chans",
            "fv_unet_chans",
            "fv_sens_chans",
            "fv_pools",
            "fv_sens_pools",
            "fv_crop_size",
            "fv_kspace_scale",
            "fv_no_extra_conv",
            # PromptMR hyperparameters — MUST be restored from the checkpoint so the
            # fixed harness (recon_eval.py, whose argparse has no --pmr-* flags)
            # rebuilds the exact architecture that was trained. Missing these makes
            # build_promptmr_model fall back to defaults -> load_state_dict shape
            # mismatch (or AttributeError).
            "pmr_cascades",
            "pmr_adj_slices",
            "pmr_n_feat0",
            "pmr_n_history",
            "pmr_n_buffer",
            "pmr_sens_n_feat0",
            "pmr_sens_chunk",
            "pmr_use_ca",
            "pmr_no_adaptive_input",
            "pmr_no_sens_per_coil",
            "pmr_learnable_prompt",
        ):
            if hasattr(saved_args, name):
                setattr(args, name, getattr(saved_args, name))

    if not hasattr(args, "model"):
        args.model = "e2e_varnet"
    if not hasattr(args, "e2e_varnet_variant"):
        args.e2e_varnet_variant = "varnet"
    if not hasattr(args, "moe_acc_threshold"):
        args.moe_acc_threshold = 6.0
    args.use_checkpoint = False

    def build_inference_model(state):
        expert = build_model(args).to(device=device)
        expert.load_state_dict(state)
        # Inference-time speedup (identical output): no_grad allows sensitivity
        # maps for all coils to be computed in one batched forward.
        if hasattr(expert, "compute_sens_per_coil"):
            expert.compute_sens_per_coil = False
        return expert

    if checkpoint.get("format") == PROMPTMR_MOE_FORMAT:
        acc4_model = build_inference_model(checkpoint["acc4_model"])
        acc8_model = build_inference_model(checkpoint["acc8_model"])
        model = PromptMRAccelerationMoE(acc4_model, acc8_model)
        print("Loaded PromptMR MoE: mask-routed acc4/acc8 experts")
    else:
        model = build_inference_model(checkpoint["model"])

    model._accepts_bbox_mask = _accepts_bbox_mask(model)

    model.eval()
    return model


def prep_volume(image_path, kspace_path, device):
    """Load one volume's k-space, mask, and bbox masks. Untimed by the harness."""
    if kspace_path is None:
        raise ValueError("kspace_path is required when INPUT_KIND='kspace'")

    with h5py.File(kspace_path, "r") as hf:
        kspace = hf["kspace"][:]
        mask = np.array(hf["mask"])
    acceleration = float(mask.size / max(float(mask.sum()), 1.0))

    with h5py.File(image_path, "r") as hf:
        if "image_label" in hf:
            num_slices, height, width = hf["image_label"].shape
        else:
            num_slices, height, width = kspace.shape[0], 384, 384
        annotations = _load_annotations(hf.attrs)
        bbox_masks = _build_bbox_masks(annotations, num_slices, (height, width))

    return {
        "kspace": kspace,
        "mask": mask,
        "bbox_masks": bbox_masks,
        "device": device,
        "num_slices": kspace.shape[0],
        "acceleration": acceleration,
    }


def _num_adj_slices(model):
    """Adjacent-slice count for 2.5D models (PromptMR); 1 for single-slice models."""
    net = getattr(model, "net", model)
    return int(getattr(net, "num_adj_slices", 1))


def recon_slice(model, ctx, s):
    """Reconstruct a single slice (batch=1). Timed by the harness.

    For 2.5D models the input k-space of the center slice ``s`` is assembled from
    its clamped adjacent neighbors (same rule as training); only the center slice
    is returned. The whole volume was preloaded in ``prep_volume`` (untimed).
    """
    device = ctx["device"]
    mask = ctx["mask"]
    kspace_vol = ctx["kspace"]
    adj = _num_adj_slices(model)
    if adj > 1:
        n = ctx["num_slices"]
        half = adj // 2
        idxs = [min(max(s + d, 0), n - 1) for d in range(-half, half + 1)]
        ks = np.concatenate([kspace_vol[j] for j in idxs], axis=0)  # (adj*coil, H, W)
    else:
        ks = kspace_vol[s]
    kspace = to_tensor(ks * mask)
    kspace = torch.stack((kspace.real, kspace.imag), dim=-1).unsqueeze(0).to(device=device)
    mask_t = torch.from_numpy(mask.reshape(1, 1, kspace.shape[-2], 1).astype(np.float32)).byte()
    mask_t = mask_t.unsqueeze(0).to(device=device)

    if hasattr(model, "forward_acceleration"):
        # Mask density was evaluated in prep_volume, outside the timed harness;
        # avoid a per-slice GPU .item() synchronisation just to select an expert.
        output = model.forward_acceleration(kspace, mask_t, ctx["acceleration"])
    elif _accepts_bbox_mask(model):
        bbox_mask = torch.from_numpy(ctx["bbox_masks"][s]).unsqueeze(0).to(device=device)
        output = model(kspace, mask_t, bbox_mask)
    else:
        output = model(kspace, mask_t)

    if isinstance(output, (tuple, list)):
        output = output[0]
    return output[0]


def test(args, model, data_loader):
    model.eval()
    device = next(model.parameters()).device
    reconstructions = defaultdict(dict)

    with torch.no_grad():
        for mask, kspace, _, _, _, _, fnames, slices in data_loader:
            kspace = kspace.to(device=device, non_blocking=True)
            mask = mask.to(device=device, non_blocking=True)
            output = model(kspace, mask)

            if isinstance(output, (tuple, list)):
                output = output[0]

            for i in range(output.shape[0]):
                reconstructions[fnames[i]][int(slices[i])] = output[i].cpu().numpy()

    for fname in reconstructions:
        reconstructions[fname] = np.stack(
            [out for _, out in sorted(reconstructions[fname].items())]
        )
    return reconstructions, None


def forward(args):
    device = torch.device(f'cuda:{args.GPU_NUM}' if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
        print('Current cuda device ', torch.cuda.current_device())
    else:
        print('Current device: CPU')

    model = load_model(args, device)

    forward_loader = create_data_loaders(data_path=args.data_path, args=args, isforward=True)
    reconstructions, inputs = test(args, model, forward_loader)
    save_reconstructions(reconstructions, args.forward_dir, inputs=inputs)
