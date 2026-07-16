"""Verify --pmr-sens-checkpoint is output-identical and saves memory.

Run on a CUDA box (A100 ideal):  python check_sens_ckpt.py

Builds one PromptMR model, runs forward+backward twice with the SAME weights and
input — once with per-coil sens checkpointing OFF, once ON — and reports:
  * max abs diff of the output   (should be ~0)
  * max abs diff of every grad   (should be ~0)
  * peak CUDA memory off vs on   (ON should be LOWER)

The two runs share weights (we only flip model.net.sens_net.sens_per_coil_ckpt),
so any nonzero diff is a real regression, not a weight mismatch.
"""
from types import SimpleNamespace

import torch

from model.promptmr.promptmr import build_promptmr_model


def main():
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        print("WARNING: no CUDA -> memory numbers are meaningless; only checks correctness.")

    args = SimpleNamespace(
        pmr_cascades=4, pmr_adj_slices=3, pmr_n_feat0=16, pmr_sens_n_feat0=12,
        pmr_n_history=0, pmr_n_buffer=4, pmr_use_ca=False,
        pmr_no_adaptive_input=False, pmr_no_sens_per_coil=False,
        pmr_learnable_prompt=False, pmr_sens_checkpoint=False,
        use_checkpoint=True,   # exercise the outer sens_net checkpoint + backward recompute
    )
    model = build_promptmr_model(args).to(dev)
    model.train()

    B, adj, coil, H, W = 1, 3, 12, 128, 128   # nc = adj*coil = 36 coil-images through the sens UNet
    nc = adj * coil
    ks = torch.randn(B, nc, H, W, 2, device=dev)
    mask = torch.zeros(B, 1, 1, W, 1, dtype=torch.bool, device=dev)
    mask[..., ::3, :] = True                 # undersample
    mask[..., W // 2 - 8:W // 2 + 8, :] = True  # contiguous ACS for num_low_frequencies=-1 auto-detect

    def run():
        model.zero_grad(set_to_none=True)
        out = model(ks, mask)
        loss = (out ** 2).mean()
        loss.backward()
        grads = torch.cat([p.grad.reshape(-1) for p in model.parameters() if p.grad is not None])
        return out.detach().clone(), grads.detach().clone(), loss.item()

    def peak():
        return torch.cuda.max_memory_allocated() / 1e6 if dev == "cuda" else 0.0

    model.net.sens_net.sens_per_coil_ckpt = False
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    out0, g0, l0 = run()
    m0 = peak()

    model.net.sens_net.sens_per_coil_ckpt = True
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    out1, g1, l1 = run()
    m1 = peak()

    out_diff = (out0 - out1).abs().max().item()
    grad_diff = (g0 - g1).abs().max().item()
    print(f"loss   off / on : {l0:.6f} / {l1:.6f}")
    print(f"output max|diff|: {out_diff:.3e}   (want ~0)")
    print(f"grad   max|diff|: {grad_diff:.3e}   (want ~0)")
    print(f"peak MiB off/on : {m0:.0f} / {m1:.0f}   (ON should be lower; Δ={m0 - m1:.0f})")

    ok = out_diff < 1e-4 and grad_diff < 1e-3
    print("\nCORRECTNESS:", "PASS ✅" if ok else "FAIL ❌ (diff too large)")
    if dev == "cuda":
        print("MEMORY:", "SAVED ✅" if m1 < m0 else "NO SAVING ⚠️ (try more coils/bigger H,W)")


if __name__ == "__main__":
    main()
