"""Lưu / nạp checkpoint. Định dạng (khớp notebook 02):
dict(model, ema, opt, scaler, history, step, cfg=asdict(cfg))."""

import glob
import os
from dataclasses import asdict

import torch

from src.config import cfg_from_dict
from src.models.unet import build_model

ARCH_KEYS = ("ch", "ch_mult", "n_res", "attn_res")


def find_checkpoint(name: str, local_dir: str = None):
    """Ưu tiên local_dir/name; không có thì tìm /kaggle/input/**/name (mới nhất trước)."""
    if local_dir and os.path.exists(os.path.join(local_dir, name)):
        return os.path.join(local_dir, name)
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    hits.sort(key=os.path.getmtime, reverse=True)
    return hits[0] if hits else None


def save_checkpoint(path, model, ema, opt, scaler, history, step, cfg):
    tmp = path + ".tmp"                 # ghi file tạm rồi đổi tên: tránh hỏng file nếu bị ngắt giữa chừng
    torch.save(dict(model=model.state_dict(), ema=ema.m.state_dict(), opt=opt.state_dict(),
                    scaler=scaler.state_dict(), history=history, step=step, cfg=asdict(cfg)), tmp)
    os.replace(tmp, path)


def load_checkpoint(path, device="cpu"):
    return torch.load(path, map_location=device, weights_only=False)


def check_arch_compat(cfg, ck_cfg: dict):
    """Báo lỗi rõ ràng nếu kiến trúc trong cfg khác kiến trúc của checkpoint."""
    diffs = []
    for k in ARCH_KEYS + ("img_size",):
        if k not in ck_cfg:
            continue
        a, b = getattr(cfg, k), ck_cfg[k]
        a, b = (tuple(a), tuple(b)) if isinstance(a, (tuple, list)) else (a, b)
        if a != b:
            diffs.append(f"{k}: cfg={a} | checkpoint={b}")
    if diffs:
        raise ValueError("Kiến trúc không khớp checkpoint:\n  " + "\n  ".join(diffs))


def load_ema_model(path, device="cpu"):
    """Dựng mô hình theo cfg lưu trong checkpoint và nạp trọng số EMA. Trả về (net, cfg, step)."""
    ck = load_checkpoint(path, "cpu")
    cfg = cfg_from_dict(ck["cfg"])
    net = build_model(cfg)
    net.load_state_dict(ck["ema"])      # strict=True: lệch kiến trúc sẽ báo lỗi ngay
    return net.to(device).eval(), cfg, ck["step"]