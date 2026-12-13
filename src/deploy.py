"""Triển khai cục bộ (GPU máy cá nhân): sinh ảnh CIFAR-10 và LSUN-church từ trọng số đã huấn luyện.

Cấu trúc:
    weight/cifar_weight/   <- ddpm_ft_ckpt.pt hoặc ddpm_ckpt.pt (hoặc cifar_ema.pt bản rút gọn)
    weight/lsun_weight/    <- ema.pt (hoặc last.pt)
    img/                   <- ảnh sinh ra

Chạy từ thư mục gốc dự án:
    python -m src.deploy                          # 5 ảnh CIFAR-10 + 5 ảnh LSUN-church
    python -m src.deploy --only lsun --n 8 --seed 1
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.diffusion.gaussian_diffusion import GaussianDiffusion
from src.models.lsun_unet import load_lsun_ema_model
from src.utils.checkpoint import load_ema_model
from src.utils.common import set_seed, to_u8

ROOT = Path(__file__).resolve().parents[1]
CIFAR_DIR = ROOT / "weight" / "cifar_weight"
LSUN_DIR = ROOT / "weight" / "lsun_weight"
IMG_DIR = ROOT / "img"

CIFAR_NAMES = ("cifar_ema.pt", "ddpm_ft_ckpt.pt", "ddpm_ckpt.pt")
LSUN_NAMES = ("ema.pt", "last.pt")
LSUN_DIFFUSION = dict(T=1000, beta_1=1e-4, beta_T=0.02)      # cố định trong notebook huấn luyện LSUN


def find_weight(folder: Path, names, override=None) -> Path:
    if override:
        p = Path(override)
        if not p.exists():
            raise FileNotFoundError(p)
        return p
    for n in names:
        if (folder / n).exists():
            return folder / n
    pts = sorted(folder.glob("*.pt"))
    if len(pts) == 1:
        return pts[0]
    raise FileNotFoundError(f"Không tìm thấy trọng số trong {folder} (cần một trong {names}, "
                            f"hoặc truyền đường dẫn bằng --cifar-ckpt / --lsun-ckpt)")


# ---- mỗi bộ dữ liệu: (hàm nạp -> net, diffusion, step, tham số lấy mẫu) ----
def load_cifar(path, device):
    net, cfg, step = load_ema_model(path, device)
    diffusion = GaussianDiffusion.from_cfg(cfg, device)
    return net, diffusion, step, dict(sigma="beta", clip_x0=False)       # đúng cách lấy mẫu của CIFAR


def load_lsun(path, device):
    net, cfg, step = load_lsun_ema_model(path, device)
    diffusion = GaussianDiffusion(device=device, img_size=cfg["resolution"], **LSUN_DIFFUSION)
    return net, diffusion, step, dict(sigma="tilde", clip_x0=True)       # đúng cách lấy mẫu của notebook LSUN


@torch.no_grad()
def generate(net, diffusion, n, **sample_kw):
    """Trả về mảng uint8 (n, H, W, 3)."""
    x, _ = diffusion.p_sample_loop(net, n=n, **sample_kw)
    return to_u8(x).permute(0, 2, 3, 1).cpu().numpy()


def save_images(imgs, prefix, grid_scale=1):
    """Lưu từng ảnh (kích thước gốc) và một ảnh ghép; grid_scale phóng to ảnh ghép (nearest) cho dễ nhìn."""
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    for i, a in enumerate(imgs):
        Image.fromarray(a).save(IMG_DIR / f"{prefix}_{i:02d}.png")
    grid = np.concatenate(list(imgs), axis=1)
    if grid_scale > 1:
        grid = grid.repeat(grid_scale, 0).repeat(grid_scale, 1)
    Image.fromarray(grid).save(IMG_DIR / f"{prefix}_grid.png")


def run_one(name, loader, path, prefix, n, seed, device, grid_scale):
    t0 = time.time()
    print(f"[{name}] nạp {path}")
    net, diffusion, step, kw = loader(path, device)
    set_seed(seed)
    print(f"[{name}] trọng số EMA bước {step}; sinh {n} ảnh (T={diffusion.T} bước) ...", flush=True)
    save_images(generate(net, diffusion, n, **kw), prefix, grid_scale)
    print(f"[{name}] xong trong {time.time() - t0:.0f}s -> {IMG_DIR}", flush=True)
    del net, diffusion
    if device == "cuda":
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description="Sinh ảnh CIFAR-10 và LSUN-church từ trọng số đã huấn luyện")
    p.add_argument("--only", choices=["cifar", "lsun"], default=None, help="mặc định: chạy cả hai")
    p.add_argument("--n", type=int, default=5, help="số ảnh mỗi bộ")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cifar-ckpt", default=None)
    p.add_argument("--lsun-ckpt", default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    if a.device != "cuda":
        print("CẢNH BÁO: không có GPU, lấy mẫu 1000 bước trên CPU sẽ rất chậm.")
    if a.only in (None, "cifar"):
        run_one("cifar10", load_cifar, find_weight(CIFAR_DIR, CIFAR_NAMES, a.cifar_ckpt),
                "cifar10", a.n, a.seed, a.device, grid_scale=8)
    if a.only in (None, "lsun"):
        run_one("lsun", load_lsun, find_weight(LSUN_DIR, LSUN_NAMES, a.lsun_ckpt),
                "lsun_church", a.n, a.seed, a.device, grid_scale=1)


if __name__ == "__main__":
    main()