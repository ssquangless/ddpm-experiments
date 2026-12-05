
import os
from dataclasses import dataclass, fields


def default_out_dir() -> str:
    return "/kaggle/working" if os.path.isdir("/kaggle/working") else "outputs"


@dataclass
class CFG:
    # --- Diffusion ---
    T: int = 1000
    beta_1: float = 1e-4
    beta_T: float = 0.02
    # --- Mô hình ---
    img_size: int = 32
    ch: int = 128
    ch_mult: tuple = (1, 2, 2, 2)      # 32x32 -> 4x4
    n_res: int = 2
    attn_res: tuple = (16,)            # self-attention ở 16x16
    dropout: float = 0.1
    # --- Huấn luyện ---
    batch_size: int = 128
    lr: float = 2e-4
    warmup: int = 5000
    grad_clip: float = 1.0
    ema_decay: float = 0.9999
    total_steps: int = 800_000
    max_minutes: float = 630           # tự dừng và lưu checkpoint khi hết thời gian
    amp: bool = True                   # mixed precision (fp16)
    log_every: int = 100
    test_every: int = 1000
    sample_every: int = 20_000         # lưu ảnh mẫu của EMA
    ckpt_every_min: float = 20.0       # lưu checkpoint định kỳ
    seed: int = 42
    # --- Đường dẫn ---
    out_dir: str = default_out_dir()
    data_root: str = ""                # "" = tự tìm trong /kaggle/input, không có thì tải về
    ckpt_name: str = "ddpm_ckpt.pt"


def cfg_from_dict(d: dict) -> CFG:
    """Dựng CFG từ dict (vd. ck['cfg']): bỏ khóa lạ, đổi list -> tuple."""
    known = {f.name for f in fields(CFG)}
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if k in known}
    return CFG(**kw)