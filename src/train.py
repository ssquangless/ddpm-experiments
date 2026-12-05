"""Huấn luyện DDPM trên CIFAR-10. Tương thích checkpoint của notebook 02-train-cifar10-full.

Dùng trong notebook:
    from src.config import CFG
    from src.train import train
    train(CFG(out_dir='/kaggle/working', max_minutes=630))     # tự tiếp tục nếu thấy ddpm_ckpt.pt

Dùng bằng dòng lệnh (từ thư mục gốc dự án):
    python -m src.train --ch 64 --batch-size 64 --steps 5000 --quick-test
"""

import argparse
import os
import time
from dataclasses import replace

import torch
from tqdm.auto import tqdm

from src.config import CFG
from src.data.datasets import batch_iter, load_cifar10, to_tensor_m11
from src.diffusion.gaussian_diffusion import GaussianDiffusion
from src.models.unet import build_model
from src.utils.checkpoint import check_arch_compat, find_checkpoint, load_checkpoint, save_checkpoint
from src.utils.common import count_params, get_device, set_seed, to_u8
from src.utils.ema import EMA


def train(cfg: CFG, resume: bool = True, resume_from: str = None, quick_test: bool = False, device=None):
    if quick_test:
        cfg = replace(cfg, total_steps=300, sample_every=150, test_every=100, log_every=20,
                      warmup=100, ckpt_name="ddpm_ckpt_quicktest.pt")
    os.makedirs(cfg.out_dir, exist_ok=True)
    device = get_device(device)
    use_amp = cfg.amp and device.type == "cuda"
    set_seed(cfg.seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print("device:", device, "| amp:", use_amp)

    # ---- Dữ liệu (toàn bộ nằm trên GPU) ----
    data = load_cifar10(cfg.data_root, download_dir=os.path.join(cfg.out_dir, "data"))
    X_train = to_tensor_m11(data["train_u8"]).to(device)
    X_test = to_tensor_m11(data["test_u8"]).to(device)

    # ---- Mô hình, EMA, optimizer ----
    diffusion = GaussianDiffusion.from_cfg(cfg, device)
    model = build_model(cfg).to(device)
    ema = EMA(model, cfg.ema_decay)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    print(f"Số tham số: {count_params(model) / 1e6:.2f}M")

    ckpt_path = os.path.join(cfg.out_dir, cfg.ckpt_name)
    history = dict(step=[], loss=[], lr=[], grad_norm=[], test_step=[], test_loss=[], samples={})
    start_step = 0
    src_path = (resume_from or find_checkpoint(cfg.ckpt_name, cfg.out_dir)) if (resume or resume_from) else None
    if src_path:
        ck = load_checkpoint(src_path, device)
        check_arch_compat(cfg, ck["cfg"])
        model.load_state_dict(ck["model"])
        ema.m.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        if "scaler" in ck:
            scaler.load_state_dict(ck["scaler"])
        history, start_step = ck["history"], ck["step"]
        print(f"Tiếp tục từ {src_path} tại bước {start_step}")
        del ck

    fixed_xt = torch.randn(64, 3, cfg.img_size, cfg.img_size,
                           generator=torch.Generator().manual_seed(123)).to(device)   # so sánh mẫu giữa các lần
    save = lambda s: save_checkpoint(ckpt_path, model, ema, opt, scaler, history, s, cfg)

    # ---- Vòng lặp huấn luyện ----
    model.train()
    data_iter = batch_iter(X_train, cfg.batch_size)
    t_begin = t_ckpt = time.time()
    loss_acc, gn_acc, n_acc = torch.zeros((), device=device), torch.zeros((), device=device), 0
    step = start_step
    pbar = tqdm(total=cfg.total_steps, initial=start_step, desc="train")

    while step < cfg.total_steps:
        x0 = next(data_iter)
        t = torch.randint(0, cfg.T, (x0.shape[0],), device=device)           # t ~ Uniform

        lr = cfg.lr * min(1.0, (step + 1) / cfg.warmup)                       # warmup tuyến tính
        for g in opt.param_groups:
            g["lr"] = lr

        loss = diffusion.loss(model, x0, t, amp=use_amp)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(opt)
        scaler.update()
        ema.update(model, step)
        step += 1

        loss_acc += loss.detach()
        gn_acc += gn.detach()
        n_acc += 1
        pbar.update(1)

        if step % cfg.log_every == 0:
            history["step"].append(step)
            history["loss"].append((loss_acc / n_acc).item())
            history["grad_norm"].append((gn_acc / n_acc).item())
            history["lr"].append(lr)
            loss_acc.zero_(); gn_acc.zero_(); n_acc = 0
            pbar.set_postfix(loss=f"{history['loss'][-1]:.4f}", lr=f"{lr:.1e}")

        if step % cfg.test_every == 0:
            history["test_step"].append(step)
            history["test_loss"].append(diffusion.eval_loss(model, X_test, amp=use_amp))

        if step % cfg.sample_every == 0 or step == cfg.total_steps:
            model.eval()
            history["samples"][step] = to_u8(diffusion.p_sample_loop(ema.m, x_t=fixed_xt, amp=use_amp)[0]).cpu()
            model.train()
            save(step)
            t_ckpt = time.time()
        elif (time.time() - t_ckpt) / 60 > cfg.ckpt_every_min:
            save(step)
            t_ckpt = time.time()

        if (time.time() - t_begin) / 60 > cfg.max_minutes:
            print(f"\nĐạt giới hạn thời gian {cfg.max_minutes} phút tại bước {step}.")
            break

    pbar.close()
    save(step)
    print(f"Xong. Bước hiện tại: {step} | thời gian phiên này: {(time.time() - t_begin) / 60:.1f} phút")
    return dict(model=model, ema=ema, history=history, step=step, diffusion=diffusion, cfg=cfg)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ch", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--steps", type=int, help="total_steps")
    p.add_argument("--lr", type=float)
    p.add_argument("--max-minutes", type=float)
    p.add_argument("--out-dir", type=str)
    p.add_argument("--data-root", type=str)
    p.add_argument("--resume-from", type=str, help="checkpoint để tiếp tục (mặc định tự tìm)")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--quick-test", action="store_true", help="chạy ~300 bước để kiểm tra mã")
    a = p.parse_args()

    over = {k: v for k, v in dict(ch=a.ch, batch_size=a.batch_size, total_steps=a.steps, lr=a.lr,
                                  max_minutes=a.max_minutes, out_dir=a.out_dir, data_root=a.data_root).items()
            if v is not None}
    train(replace(CFG(), **over), resume=not a.no_resume, resume_from=a.resume_from, quick_test=a.quick_test)


if __name__ == "__main__":
    main()