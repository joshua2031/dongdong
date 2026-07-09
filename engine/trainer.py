import shutil
import numpy as np
import torch
import time

from collections import defaultdict
from data.load_data import create_data_loaders
from common.utils import save_reconstructions, ssim_loss
from common.loss_function import CompositeReconLoss
from model.registry import build_model

import os

def train_epoch(args, epoch, model, data_loader, optimizer, loss_type):
    model.train()
    device = next(model.parameters()).device
    start_epoch = start_iter = time.perf_counter()
    len_loader = len(data_loader)
    accum_steps = max(1, int(getattr(args, "accum_steps", 1)))
    total_loss = 0.
    optimizer.zero_grad(set_to_none=True)

    for iter, data in enumerate(data_loader):
        mask, kspace, target, maximum, bbox_mask, _, _ = data
        mask = mask.to(device=device, non_blocking=True)
        kspace = kspace.to(device=device, non_blocking=True)
        target = target.to(device=device, non_blocking=True)
        maximum = maximum.to(device=device, non_blocking=True)
        bbox_mask = bbox_mask.to(device=device, non_blocking=True)

        output = model(kspace, mask)
        loss = loss_type(output, target, maximum, bbox_mask)

        group_start = (iter // accum_steps) * accum_steps
        group_end = min(group_start + accum_steps, len_loader)
        group_size = group_end - group_start
        (loss / group_size).backward()

        is_update_step = ((iter + 1) % accum_steps == 0) or (iter + 1 == len_loader)
        if is_update_step:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item()

        if iter % args.report_interval == 0:
            print(
                f'Epoch = [{epoch:3d}/{args.num_epochs:3d}] '
                f'Iter = [{iter:4d}/{len(data_loader):4d}] '
                f'Loss = {loss.item():.4g} '
                f'Accum = [{(iter % accum_steps) + 1}/{group_size}] '
                f'Time = {time.perf_counter() - start_iter:.4f}s',
            )
            start_iter = time.perf_counter()
    total_loss = total_loss / len_loader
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
        for iter, data in enumerate(data_loader):
            mask, kspace, target, maximum, bbox_mask, fnames, slices = data
            kspace = kspace.to(device=device, non_blocking=True)
            mask = mask.to(device=device, non_blocking=True)
            target = target.to(device=device, non_blocking=True)
            maximum = maximum.to(device=device, non_blocking=True)
            bbox_mask = bbox_mask.to(device=device, non_blocking=True)
            output = model(kspace, mask)
            loss = loss_type(output, target, maximum, bbox_mask)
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
    if total_examples > 0:
        metric_loss = total_loss
        num_subjects = total_examples
    else:
        metric_loss = sum([ssim_loss(targets[fname], reconstructions[fname]) for fname in reconstructions])
        num_subjects = len(reconstructions)
    return metric_loss, num_subjects, reconstructions, targets, None, time.perf_counter() - start


def save_model(args, exp_dir, epoch, model, optimizer, best_val_loss, is_new_best, scheduler=None):
    checkpoint = {
        'epoch': epoch,
        'args': args,
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'best_val_loss': best_val_loss,
        'exp_dir': exp_dir
    }
    if scheduler is not None:
        checkpoint['scheduler'] = scheduler.state_dict()

    torch.save(
        checkpoint,
        f=exp_dir / 'model.pt'
    )
    if is_new_best:
        shutil.copyfile(exp_dir / 'model.pt', exp_dir / 'best_model.pt')


def build_scheduler(args, optimizer):
    scheduler_name = getattr(args, "lr_scheduler", "none")
    if scheduler_name == "none":
        return None
    if scheduler_name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.num_epochs,
            eta_min=getattr(args, "min_lr", 1e-6),
        )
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

    loss_type = CompositeReconLoss(
        full_ssim_weight=getattr(args, "full_ssim_weight", 1.0),
        bbox_ssim_weight=getattr(args, "bbox_ssim_weight", 0.1),
        l1_weight=getattr(args, "l1_weight", 0.05),
        bbox_l1_boost=getattr(args, "bbox_l1_boost", 3.0),
    ).to(device=device)
    optimizer = torch.optim.Adam(model.parameters(), args.lr)
    scheduler = build_scheduler(args, optimizer)
    if scheduler is not None:
        print(
            f'LR scheduler: {args.lr_scheduler} '
            f'(base_lr={args.lr:g}, min_lr={args.min_lr:g})'
        )

    best_val_loss = torch.tensor(float("inf"), device=device)
    start_epoch = 0

    
    train_loader = create_data_loaders(data_path = args.data_path_train, args = args, shuffle=True)
    val_loader = create_data_loaders(data_path = args.data_path_val, args = args)
    
    val_loss_log = np.empty((0, 2))
    for epoch in range(start_epoch, args.num_epochs):
        print(f'Epoch #{epoch:2d} ............... {args.net_name} ...............')
        
        train_loss, train_time = train_epoch(args, epoch, model, train_loader, optimizer, loss_type)
        val_loss, num_subjects, reconstructions, targets, inputs, val_time = validate(args, model, val_loader, loss_type)
        train_loss = torch.tensor(train_loss, device=device)
        val_loss = torch.tensor(val_loss, device=device)
        num_subjects = torch.tensor(num_subjects, device=device).clamp_min(1)
        val_loss = val_loss / num_subjects
        
        val_loss_log = np.append(val_loss_log, np.array([[epoch, val_loss.item()]]), axis=0)
        file_path = os.path.join(args.val_loss_dir, "val_loss_log")
        np.save(file_path, val_loss_log)
        print(f"loss file saved! {file_path}")

        is_new_best = val_loss < best_val_loss
        best_val_loss = torch.minimum(best_val_loss, val_loss)

        current_lr = optimizer.param_groups[0]['lr']
        save_model(args, args.exp_dir, epoch + 1, model, optimizer, best_val_loss, is_new_best, scheduler)
        print(
            f'Epoch = [{epoch:4d}/{args.num_epochs:4d}] TrainLoss = {train_loss:.4g} '
            f'ValLoss = {val_loss:.4g} LR = {current_lr:.4g} '
            f'TrainTime = {train_time:.4f}s ValTime = {val_time:.4f}s',
        )
        if scheduler is not None:
            scheduler.step()

        if is_new_best:
            print("@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@NewRecord@@@@@@@@@@@@@@@@@@@@@@@@@@@@")
            start = time.perf_counter()
            save_reconstructions(reconstructions, args.val_dir, targets=targets, inputs=inputs)
            print(
                f'ForwardTime = {time.perf_counter() - start:.4f}s',
            )
