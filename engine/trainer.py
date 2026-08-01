import shutil
import inspect
import numpy as np
import torch
import time
import json

from collections import defaultdict
from pathlib import Path

import h5py

from data.load_data import create_data_loaders
from common.utils import save_reconstructions
from common.loss_function import CompositeReconLoss
from common.metrics import SSIM, foreground_mask, ssim_full, ssim_bbox
from common.reproducibility import capture_rng_state, restore_rng_state
from model.registry import build_model

import os


_CLIP_SUPPORTS_FOREACH = "foreach" in inspect.signature(
    torch.nn.utils.clip_grad_norm_
).parameters


def _load_annotations(attrs):
    """Parse the `annotations` H5 attr the same way the leaderboard scorer does."""
    ann = attrs.get("annotations", "{}")
    if isinstance(ann, bytes):
        ann = ann.decode("utf-8")
    if hasattr(ann, "item"):
        ann = ann.item()
    if isinstance(ann, dict):
        return ann
    if not ann:
        return {}
    try:
        return json.loads(ann)
    except (TypeError, json.JSONDecodeError):
        return {}


def evaluate_metric(args, reconstructions, targets):
    """Leaderboard-style scoring on the validation set (mirrors recon_eval.py).

    SSIM_full is averaged over every slice inside its foreground mask; SSIM_bbox
    is averaged over annotation boxes only. Each is micro-averaged within acc4 /
    acc8 and then the two accelerations are macro-averaged, exactly like the
    leaderboard `(acc4 + acc8) / 2`. Final score = 0.5*full + 0.5*bbox.
    """
    device = torch.device(f'cuda:{args.GPU_NUM}' if torch.cuda.is_available() else 'cpu')
    ssim = SSIM().to(device=device)
    image_dir = Path(args.data_path_val) / "image"

    full = {"acc4": [0.0, 0], "acc8": [0.0, 0]}
    bbox = {"acc4": [0.0, 0], "acc8": [0.0, 0]}

    for fname, recon_vol in reconstructions.items():
        acc = "acc4" if "acc4" in str(fname) else "acc8"
        target_vol = targets[fname]
        with h5py.File(image_dir / fname, "r") as hf:
            maximum = hf.attrs["max"]
            annotations = _load_annotations(dict(hf.attrs))

        for s in range(target_vol.shape[0]):
            target_np = target_vol[s]
            recon_t = torch.from_numpy(recon_vol[s]).to(device=device)
            target_t = torch.from_numpy(target_np).to(device=device)
            mask_t = torch.from_numpy(foreground_mask(target_np)).to(device=device).float()

            value = ssim_full(ssim, recon_t, target_t, mask_t, maximum)
            if value is not None:
                full[acc][0] += value
                full[acc][1] += 1
            for box in annotations.get(str(s), []):
                value = ssim_bbox(ssim, recon_t, target_t, box, maximum)
                if value is not None:
                    bbox[acc][0] += value
                    bbox[acc][1] += 1

    def _macro(scores):
        a4 = scores["acc4"][0] / scores["acc4"][1] if scores["acc4"][1] > 0 else 0.0
        a8 = scores["acc8"][0] / scores["acc8"][1] if scores["acc8"][1] > 0 else 0.0
        selected = getattr(args, "data_acceleration", "all")
        if selected == "acc4":
            return a4, a4, a8
        if selected == "acc8":
            return a8, a4, a8
        return (a4 + a8) / 2, a4, a8

    full_score, f4, f8 = _macro(full)
    bbox_score, b4, b8 = _macro(bbox)
    return {
        "score": 0.5 * full_score + 0.5 * bbox_score,
        "ssim_full": full_score,
        "ssim_bbox": bbox_score,
        "full_acc4": f4, "full_acc8": f8,
        "bbox_acc4": b4, "bbox_acc8": b8,
    }

def train_epoch(args, epoch, model, data_loader, optimizer, loss_type):
    model.train()
    device = next(model.parameters()).device
    if device.type == "cuda":
        # Report actual live/peak tensor allocation separately from PyTorch's
        # cached reservation (the larger value shown by nvidia-smi as FB memory).
        torch.cuda.reset_peak_memory_stats(device)
    start_epoch = start_iter = time.perf_counter()
    len_loader = len(data_loader)
    accum_steps = max(1, int(getattr(args, "accum_steps", 1)))
    max_grad_norm = float(getattr(args, "max_grad_norm", 0.0))
    # Keep the running loss on-device.  Calling loss.item() every iteration
    # synchronizes the complete CUDA stream and prevents useful CPU/DataLoader
    # overlap; only reporting and epoch completion need a host scalar.
    total_loss = torch.zeros((), device=device)
    optimizer.zero_grad(set_to_none=True)

    for iter, data in enumerate(data_loader):
        mask, kspace, target, maximum, bbox_mask, boxes, _, _ = data
        mask = mask.to(device=device, non_blocking=True)
        kspace = kspace.to(device=device, non_blocking=True)
        target = target.to(device=device, non_blocking=True)
        maximum = maximum.to(device=device, non_blocking=True)
        bbox_mask = bbox_mask.to(device=device, non_blocking=True)
        # Box coordinates are Python slice indices in CompositeReconLoss.  Keep
        # them on CPU instead of copying to CUDA and immediately synchronizing
        # them back to CPU inside the loss.

        output = model(kspace, mask)
        loss = loss_type(output, target, maximum, bbox_mask, boxes)

        group_start = (iter // accum_steps) * accum_steps
        group_end = min(group_start + accum_steps, len_loader)
        group_size = group_end - group_start
        (loss / group_size).backward()

        is_update_step = ((iter + 1) % accum_steps == 0) or (iter + 1 == len_loader)
        if is_update_step:
            if max_grad_norm > 0:
                clip_kwargs = {"foreach": True} if _CLIP_SUPPORTS_FOREACH else {}
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, **clip_kwargs)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.detach()

        if iter % args.report_interval == 0:
            loss_value = loss.detach().item()
            cuda_memory = ""
            if device.type == "cuda":
                gib = 1024 ** 3
                cuda_memory = (
                    f' CUDA = [alloc {torch.cuda.memory_allocated(device) / gib:.2f}GiB, '
                    f'peak {torch.cuda.max_memory_allocated(device) / gib:.2f}GiB, '
                    f'reserved {torch.cuda.memory_reserved(device) / gib:.2f}GiB, '
                    f'peak_reserved {torch.cuda.max_memory_reserved(device) / gib:.2f}GiB]'
                )
            print(
                f'Epoch = [{epoch:3d}/{args.num_epochs:3d}] '
                f'Iter = [{iter:4d}/{len(data_loader):4d}] '
                f'Loss = {loss_value:.4g} '
                f'Accum = [{(iter % accum_steps) + 1}/{group_size}] '
                f'Time = {time.perf_counter() - start_iter:.4f}s'
                f'{cuda_memory}',
            )
            start_iter = time.perf_counter()
    total_loss = (total_loss / len_loader).item()
    return total_loss, time.perf_counter() - start_epoch


def validate(args, model, data_loader, loss_type):
    model.eval()
    device = next(model.parameters()).device
    reconstructions = defaultdict(dict)
    targets = defaultdict(dict)
    start = time.perf_counter()
    total_loss = 0.
    total_examples = 0

    with torch.no_grad():
        for data in data_loader:
            mask, kspace, target, maximum, bbox_mask, boxes, fnames, slices = data
            kspace = kspace.to(device=device, non_blocking=True)
            mask = mask.to(device=device, non_blocking=True)
            target = target.to(device=device, non_blocking=True)
            maximum = maximum.to(device=device, non_blocking=True)
            bbox_mask = bbox_mask.to(device=device, non_blocking=True)
            # Keep boxes on CPU; the bbox loss consumes them as slice indices.
            output = model(kspace, mask)
            loss = loss_type(output, target, maximum, bbox_mask, boxes)
            total_loss += loss.item() * output.shape[0]
            total_examples += output.shape[0]

            for i in range(output.shape[0]):
                reconstructions[fnames[i]][int(slices[i])] = output[i].cpu().numpy()
                targets[fnames[i]][int(slices[i])] = target[i].cpu().numpy()

    for fname in reconstructions:
        reconstructions[fname] = np.stack(
            [out for _, out in sorted(reconstructions[fname].items())]
        )
    for fname in targets:
        targets[fname] = np.stack(
            [out for _, out in sorted(targets[fname].items())]
        )

    # Composite loss is kept only as a training monitor; model selection uses the
    # leaderboard metric below (SSIM_full / SSIM_bbox, acc4/acc8 separated).
    val_loss = total_loss / max(1, total_examples)
    metric = evaluate_metric(args, reconstructions, targets)
    return val_loss, metric, reconstructions, targets, time.perf_counter() - start


def save_model(args, exp_dir, epoch, model, optimizer, best_score, is_new_best, scheduler=None):
    checkpoint = {
        'epoch': epoch,
        'args': args,
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'best_score': best_score,
        'best_val_loss': best_score,  # backward-compat: reconstructor/test_part read this key
        'exp_dir': exp_dir,
        'rng_state': capture_rng_state(),
    }
    if scheduler is not None:
        checkpoint['scheduler'] = scheduler.state_dict()

    # Atomic replacement keeps the previous completed checkpoint intact if the
    # process is interrupted while serialising a large model/optimizer state.
    model_path = exp_dir / 'model.pt'
    model_tmp = exp_dir / 'model.pt.tmp'
    torch.save(checkpoint, f=model_tmp)
    os.replace(model_tmp, model_path)
    if is_new_best:
        best_path = exp_dir / 'best_model.pt'
        best_tmp = exp_dir / 'best_model.pt.tmp'
        shutil.copyfile(model_path, best_tmp)
        os.replace(best_tmp, best_path)


def save_val_log(args, val_loss_log):
    """Atomically store the epoch log so interruption cannot corrupt resume."""
    final_path = Path(args.val_loss_dir) / "val_loss_log.npy"
    tmp_path = Path(args.val_loss_dir) / "val_loss_log.npy.tmp"
    with open(tmp_path, "wb") as handle:
        np.save(handle, val_loss_log)
    os.replace(tmp_path, final_path)
    return final_path.with_suffix("")


def load_weights_only(path, model, device):
    """Initialise model WEIGHTS ONLY from a checkpoint (for --init-from fine-tuning).

    Unlike load_checkpoint, this ignores optimizer/scheduler/epoch/best_score so the
    run starts fresh (epoch 0, fresh LR schedule) but with the base model's learned
    weights. strict=False tolerates minor base-vs-expert architecture differences
    (e.g. a per-expert capacity change): matching layers load, the rest are reported.
    """
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    state = checkpoint['model'] if isinstance(checkpoint, dict) and 'model' in checkpoint else checkpoint
    result = model.load_state_dict(state, strict=False)
    missing = list(getattr(result, "missing_keys", []))
    unexpected = list(getattr(result, "unexpected_keys", []))
    print(f"--init-from: loaded weights from {path}; optimizer/scheduler/epoch start fresh.")
    if missing or unexpected:
        print(f"  {len(missing)} params kept at init, {len(unexpected)} checkpoint params ignored "
              f"(expected only if the fine-tune architecture differs from the base).")


def load_checkpoint(args, model, optimizer, scheduler, device, val_loss_log):
    """Restore model/optimizer/scheduler/epoch/best_score from checkpoints/model.pt."""
    ckpt_path = args.exp_dir / 'model.pt'
    if not ckpt_path.exists():
        print(f"--resume set but {ckpt_path} not found; starting from scratch.")
        return 0, float("-inf"), val_loss_log

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model'])
    if 'optimizer' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer'])
    if scheduler is not None and 'scheduler' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler'])
    if restore_rng_state(checkpoint.get('rng_state')):
        print("Restored Python/NumPy/PyTorch CPU+CUDA RNG state.")
    else:
        print("[WARNING] Checkpoint has no RNG state; resume remains deterministic by epoch/sample, "
              "but stochastic model operations may not exactly match uninterrupted training.")

    start_epoch = int(checkpoint.get('epoch', 0))
    best_score = checkpoint.get('best_score', float("-inf"))
    if hasattr(best_score, 'item'):
        best_score = best_score.item()
    # An older checkpoint may only carry a (lower-is-better) loss under best_val_loss;
    # ignore it and let the first resumed epoch re-establish the score-based best.
    if 'best_score' not in checkpoint:
        best_score = float("-inf")

    # Continue the val-loss curve if it is on disk and shape-compatible.
    log_path = os.path.join(args.val_loss_dir, "val_loss_log.npy")
    if os.path.exists(log_path):
        prev = np.load(log_path)
        if prev.ndim == 2 and prev.shape[1] == val_loss_log.shape[1]:
            val_loss_log = prev[prev[:, 0] < start_epoch]

    print(f"Resumed from {ckpt_path}: start_epoch={start_epoch}, best_score={best_score:.4f}")
    return start_epoch, best_score, val_loss_log


def load_fork_checkpoint(path, model, optimizer, scheduler, device, expected_epoch=None):
    """Fork a new expert with the base model's full training state.

    Unlike ``--init-from``, this preserves the optimizer moments, scheduler
    position, and completed epoch.  Validation history/best score are reset so
    each acceleration expert selects its own best checkpoint in its new result
    directory.
    """
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    required = ("model", "optimizer", "epoch")
    missing = [key for key in required if key not in checkpoint]
    if missing:
        raise ValueError(f"--fork-from checkpoint is missing required keys: {missing}")
    if scheduler is not None and "scheduler" not in checkpoint:
        raise ValueError("--fork-from checkpoint has no scheduler state")

    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(checkpoint["scheduler"])
    if restore_rng_state(checkpoint.get("rng_state")):
        print("Restored base Python/NumPy/PyTorch CPU+CUDA RNG state for expert fork.")
    else:
        print("[WARNING] Base checkpoint has no RNG state; expert data/augmentation remain "
              "deterministic, but stochastic model operations may differ.")
    start_epoch = int(checkpoint["epoch"])
    if expected_epoch is not None and start_epoch != int(expected_epoch):
        raise ValueError(
            f"--fork-from expected completed epoch {expected_epoch}, "
            f"but checkpoint contains epoch {start_epoch}"
        )
    print(
        f"Forked full training state from {path}: start_epoch={start_epoch}, "
        "optimizer/scheduler preserved; expert best score reset."
    )
    return start_epoch


def build_scheduler(args, optimizer):
    scheduler_name = getattr(args, "lr_scheduler", "none")
    if scheduler_name == "none":
        return None
    if scheduler_name == "cosine":
        min_lr = getattr(args, "min_lr", 1e-6)
        warmup_epochs = int(getattr(args, "warmup_epochs", 0))
        schedule_epochs = getattr(args, "lr_scheduler_epochs", None)
        schedule_epochs = args.num_epochs if schedule_epochs is None else int(schedule_epochs)
        if schedule_epochs < 1:
            raise ValueError("--lr-scheduler-epochs must be at least 1")
        warmup_epochs = max(0, min(warmup_epochs, schedule_epochs - 1))
        cosine_epochs = max(1, schedule_epochs - warmup_epochs)
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=cosine_epochs,
            eta_min=min_lr,
        )
        if warmup_epochs > 0:
            # Linear warmup up to base_lr over the first `warmup_epochs` epochs, then
            # cosine anneal down to min_lr over the remainder. Warmup starts at
            # --warmup-start-lr (defaults to min_lr, i.e. warm up from the cosine floor).
            warmup_start_lr = getattr(args, "warmup_start_lr", None)
            if warmup_start_lr is None or warmup_start_lr <= 0:
                warmup_start_lr = min_lr
            start_factor = min(1.0, max(warmup_start_lr / args.lr, 1e-8))
            warmup = torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=start_factor,
                end_factor=1.0,
                total_iters=warmup_epochs,
            )
            return torch.optim.lr_scheduler.SequentialLR(
                optimizer,
                schedulers=[warmup, cosine],
                milestones=[warmup_epochs],
            )
        return cosine
    raise ValueError(f"Unsupported lr scheduler: {scheduler_name}")

        
def train(args):
    device = torch.device(f'cuda:{args.GPU_NUM}' if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
        print('Current cuda device: ', torch.cuda.current_device())
    else:
        print('Current device: CPU')

    if getattr(args, "accum_steps", 1) < 1:
        raise ValueError("--accum-steps must be at least 1")
    effective_batch_size = args.batch_size * args.accum_steps
    print(
        f'Gradient accumulation: {args.accum_steps} step(s), '
        f'effective batch size: {effective_batch_size}'
    )

    model = build_model(args)
    model.to(device=device)
    if getattr(args, "model", None) == "promptmr":
        use_checkpoint = bool(getattr(args, "use_checkpoint", False))
        outer_sens = use_checkpoint and not bool(
            getattr(args, "pmr_no_sens_outer_checkpoint", False)
        )
        inner_sens = bool(getattr(args, "pmr_sens_checkpoint", False))
        uncheckpoint_last = int(getattr(args, "pmr_uncheckpoint_last", 0))
        num_cascades = int(getattr(args, "pmr_cascades", 8))
        checkpointed_cascades = num_cascades - uncheckpoint_last if use_checkpoint else 0
        print(
            "PromptMR checkpoint policy: "
            f"sens_outer={'on' if outer_sens else 'off'}, "
            f"sens_chunk={'on' if inner_sens else 'off'}, "
            f"cascades={checkpointed_cascades} checkpointed + "
            f"{num_cascades - checkpointed_cascades} activation-saved"
        )

    loss_type = CompositeReconLoss(
        full_ssim_weight=getattr(args, "full_ssim_weight", 1.0),
        bbox_ssim_weight=getattr(args, "bbox_ssim_weight", 0.1),
        l1_weight=getattr(args, "l1_weight", 0.05),
        bbox_l1_boost=getattr(args, "bbox_l1_boost", 3.0),
    ).to(device=device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=getattr(args, "weight_decay", 0.0)
    )
    scheduler = build_scheduler(args, optimizer)
    if scheduler is not None:
        print(
            f'LR scheduler: {args.lr_scheduler} '
            f'(base_lr={args.lr:g}, min_lr={args.min_lr:g}, '
            f'warmup_epochs={getattr(args, "warmup_epochs", 0)}, '
            f'horizon={getattr(args, "lr_scheduler_epochs", None) or args.num_epochs})'
        )

    best_score = float("-inf")
    start_epoch = 0

    # columns: epoch, composite val loss, SSIM_full, SSIM_bbox, final score
    val_loss_log = np.empty((0, 5))

    ckpt_path = args.exp_dir / 'model.pt'
    if getattr(args, "resume", False) and ckpt_path.exists():
        # Continue an interrupted run: restores weights + optimizer + scheduler + epoch.
        start_epoch, best_score, val_loss_log = load_checkpoint(
            args, model, optimizer, scheduler, device, val_loss_log
        )
    elif getattr(args, "fork_from", None):
        # First launch of an acceleration expert: preserve the base model's full
        # training state.  A later restart finds the expert's local model.pt and
        # therefore takes the --resume branch above.
        start_epoch = load_fork_checkpoint(
            args.fork_from, model, optimizer, scheduler, device,
            expected_epoch=getattr(args, "fork_epoch", None),
        )
        best_score = float("-inf")
        val_loss_log = np.empty((0, 5))
    elif getattr(args, "init_from", None):
        # Start a NEW run from a base checkpoint's WEIGHTS only (MoE fine-tuning):
        # optimizer/scheduler/epoch stay fresh so the fine-tune gets its own (lower)
        # LR schedule from epoch 0. --resume can be left on too: the first launch
        # takes this branch, and any crash-restart takes the branch above (which
        # keeps fine-tune progress instead of re-initialising from the base).
        load_weights_only(args.init_from, model, device)

    from data.mri_augment import build_augmentor
    augmentor = build_augmentor(args)  # None unless --aug-on; MRAugment applies to train only
    if augmentor is not None:
        print(f'MRAugment: on (schedule={getattr(args, "aug_schedule", "exp")}, '
              f'strength={getattr(args, "aug_strength", 0.0)}, '
              f'delay={getattr(args, "aug_delay", 0)}, '
              f'horizon={getattr(args, "aug_schedule_epochs", None) or args.num_epochs})')

    if getattr(args, "no_val", False):
        # Fold the val set into training (train + val) and disable validation.
        # The val data is now training data, so it is augmented like the rest.
        print("Validation DISABLED (--no-val): training on train + val combined.")
        train_loader = create_data_loaders(
            data_path=[args.data_path_train, args.data_path_val],
            args=args, shuffle=True, augmentor=augmentor,
        )
        val_loader = None
    else:
        train_loader = create_data_loaders(data_path = args.data_path_train, args = args, shuffle=True, augmentor=augmentor)
        val_loader = create_data_loaders(data_path = args.data_path_val, args = args)

    print(
        f'Data acceleration: {getattr(args, "data_acceleration", "all")} | '
        f'train slices={len(train_loader.dataset)} | '
        f'val slices={len(val_loader.dataset) if val_loader is not None else 0}'
    )

    _run_epochs(
        args, model, optimizer, scheduler, loss_type,
        train_loader, val_loader, start_epoch, best_score, val_loss_log, augmentor,
    )


def _run_epochs(args, model, optimizer, scheduler, loss_type,
                train_loader, val_loader, start_epoch, best_score, val_loss_log, augmentor=None):
    epoch = start_epoch
    try:
      for epoch in range(start_epoch, args.num_epochs):
        print(f'Epoch #{epoch:2d} ............... {args.net_name} ...............')

        if augmentor is not None:
            augmentor.set_epoch(epoch)  # drives the MRAugment probability schedule
        if hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)

        train_loss, train_time = train_epoch(args, epoch, model, train_loader, optimizer, loss_type)
        current_lr = optimizer.param_groups[0]['lr']

        if val_loader is not None:
            val_loss, metric, reconstructions, targets, val_time = validate(args, model, val_loader, loss_type)
            score = metric["score"]

            val_loss_log = np.append(
                val_loss_log,
                np.array([[epoch, val_loss, metric["ssim_full"], metric["ssim_bbox"], score]]),
                axis=0,
            )
            file_path = save_val_log(args, val_loss_log)
            print(f"loss file saved! {file_path}")

            is_new_best = score > best_score
            best_score = max(best_score, score)

            # Advance the schedule before serialising so a resumed/forked run
            # starts the next epoch at exactly the same LR as uninterrupted training.
            if scheduler is not None:
                scheduler.step()
            save_model(args, args.exp_dir, epoch + 1, model, optimizer, best_score, is_new_best, scheduler)
            print(
                f'Epoch = [{epoch:4d}/{args.num_epochs:4d}] TrainLoss = {train_loss:.4g} '
                f'ValLoss = {val_loss:.4g} Score = {score:.4f} '
                f'SSIM_full = {metric["ssim_full"]:.4f} SSIM_bbox = {metric["ssim_bbox"]:.4f} '
                f'LR = {current_lr:.4g} TrainTime = {train_time:.1f}s ValTime = {val_time:.1f}s',
            )
            print(
                f'  acc4: full={metric["full_acc4"]:.4f} bbox={metric["bbox_acc4"]:.4f} | '
                f'acc8: full={metric["full_acc8"]:.4f} bbox={metric["bbox_acc8"]:.4f}'
            )
            if is_new_best:
                print("@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@NewRecord@@@@@@@@@@@@@@@@@@@@@@@@@@@@")
                start = time.perf_counter()
                save_reconstructions(reconstructions, args.val_dir, targets=targets)
                print(
                    f'ForwardTime = {time.perf_counter() - start:.4f}s',
                )
        else:
            # --no-val: no held-out set (val folded into training). There is no score
            # to rank on, so keep best_model.pt == the latest completed epoch: a manual
            # stop (Ctrl-C) at any point leaves the most recent weights ready for
            # recon_eval, which loads best_model.pt. train loss is logged for monitoring.
            val_loss_log = np.append(
                val_loss_log,
                np.array([[epoch, train_loss, np.nan, np.nan, np.nan]]),
                axis=0,
            )
            save_val_log(args, val_loss_log)

            if scheduler is not None:
                scheduler.step()
            save_model(args, args.exp_dir, epoch + 1, model, optimizer, best_score, True, scheduler)
            print(
                f'Epoch = [{epoch:4d}/{args.num_epochs:4d}] TrainLoss = {train_loss:.4g} '
                f'LR = {current_lr:.4g} TrainTime = {train_time:.1f}s '
                f'(no-val: best_model.pt = this epoch)'
            )
    except KeyboardInterrupt:
        print("\nKeyboardInterrupt — discarding the partial epoch for reproducible resume.")
        # model.pt already represents the last COMPLETED epoch. Overwriting it
        # with partially-updated weights and then replaying the full epoch would
        # diverge from uninterrupted training. Restart from that clean boundary.
        ckpt_path = args.exp_dir / 'model.pt'
        if ckpt_path.exists():
            print(f"Kept {ckpt_path}. Re-run with --resume; epoch {epoch} restarts cleanly.")
        else:
            print("No completed epoch exists yet; the next run restarts from epoch 0.")
        # Propagate SIGINT as a non-zero exit so the one-GPU master workflow does
        # not continue into an expert/package phase from an incomplete checkpoint.
        raise
