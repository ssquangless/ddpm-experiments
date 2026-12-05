"""Sinh ảnh từ checkpoint (trọng số EMA).

Trong notebook:
    from src.utils.checkpoint import load_ema_model
    from src.diffusion.gaussian_diffusion import GaussianDiffusion
    from src.sample import generate_images
    net, cfg, step = load_ema_model(path, 'cuda')
    imgs = generate_images(net, GaussianDiffusion.from_cfg(cfg, 'cuda'), n=64)      # uint8 (n,3,32,32)

Dòng lệnh (một 'worker', lưu từng lô .npy; chạy nhiều worker cho nhiều GPU bằng CUDA_VISIBLE_DEVICES):
    python -m src.sample --ckpt ddpm_ckpt.pt --out gen --tag g0 --n 5000 --seed 1 --bs 500
"""

import argparse
import os
import time

import numpy as np
import torch

from src.diffusion.gaussian_diffusion import GaussianDiffusion
from src.utils.checkpoint import find_checkpoint, load_ema_model
from src.utils.common import set_seed, to_u8


@torch.no_grad()
def generate_images(net, diffusion, n, bs=500, amp=None):
    """Sinh n ảnh, trả về tensor uint8 (n,3,H,W) trên CPU."""
    outs = []
    for i in range(0, n, bs):
        x, _ = diffusion.p_sample_loop(net, n=min(bs, n - i), amp=amp)
        outs.append(to_u8(x).cpu())
    return torch.cat(outs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=None, help="mặc định: tự tìm ddpm_ckpt.pt")
    p.add_argument("--out", default="outputs/gen")
    p.add_argument("--tag", default="g0")
    p.add_argument("--n", type=int, default=64, help="số ảnh tối đa của worker này")
    p.add_argument("--bs", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--deadline", type=float, default=None, help="unix time; không bắt đầu lô mới nếu không kịp")
    p.add_argument("--grid", default=None, help="đường dẫn .png lưu lưới 64 ảnh đầu (tùy chọn)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    ckpt = a.ckpt or find_checkpoint("ddpm_ckpt.pt", "outputs")
    assert ckpt, "Không tìm thấy checkpoint, hãy truyền --ckpt"
    net, cfg, step = load_ema_model(ckpt, a.device)
    diffusion = GaussianDiffusion.from_cfg(cfg, a.device)
    set_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    print(f"[{a.tag}] model step {step}, bắt đầu", flush=True)

    done, k, last, first = 0, 0, None, None
    while done < a.n:
        if a.deadline and time.time() + (last * 1.05 if last else 0) > a.deadline:
            break
        t0 = time.time()
        m = min(a.bs, a.n - done)
        x = generate_images(net, diffusion, m, bs=m).numpy()                    # (m,3,32,32) uint8
        tmp, fin = f"{a.out}/{a.tag}_{k:04d}.tmp", f"{a.out}/{a.tag}_{k:04d}.npy"
        with open(tmp, "wb") as f:
            np.save(f, x)
        os.replace(tmp, fin)
        first = x if first is None else first
        last, done, k = time.time() - t0, done + m, k + 1
        print(f"[{a.tag}] lô {k}: {m} ảnh, {last / 60:.1f} phút (tổng {done})", flush=True)

    if a.grid and first is not None:
        from torchvision.utils import save_image
        save_image(torch.from_numpy(first[:64]).float() / 255, a.grid, nrow=8)
    print(f"[{a.tag}] xong, {k} lô, {done} ảnh", flush=True)


if __name__ == "__main__":
    main()