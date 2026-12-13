import numpy as np
import torch
import torch.nn.functional as F

from src.diffusion.schedule import linear_schedule_64


class GaussianDiffusion:
    def __init__(self, T=1000, beta_1=1e-4, beta_T=0.02, device="cpu", img_size=32, channels=3):
        self.T, self.img_size, self.channels = T, img_size, channels
        self.device = torch.device(device)
        s = linear_schedule_64(T, beta_1, beta_T)
        f32 = lambda a: a.float().to(self.device)
        self.betas, self.alphas, self.abar = f32(s["betas"]), f32(s["alphas"]), f32(s["abar"])
        self.sqrt_alphas = self.alphas.sqrt()
        self.sqrt_abar = self.abar.sqrt()
        self.sqrt_1m_abar = (1 - self.abar).sqrt()
        self.post_var = f32(s["post_var"])
        # hệ số trung bình posterior q(x_{t-1}|x_t, x0): mean = post_c0*x0 + post_ct*x_t (dùng khi clip_x0=True)
        prev = torch.cat([torch.ones(1, dtype=torch.float64), s["abar"][:-1]])
        self.post_c0 = f32(s["betas"] * prev.sqrt() / (1 - s["abar"]))
        self.post_ct = f32((1 - prev) * s["alphas"].sqrt() / (1 - s["abar"]))

    @classmethod
    def from_cfg(cls, cfg, device="cpu"):
        return cls(cfg.T, cfg.beta_1, cfg.beta_T, device, cfg.img_size)

    @staticmethod
    def bc(a, t):
        """Lấy a[t] rồi reshape (B,1,1,1) để broadcast với ảnh."""
        return a[t].view(-1, 1, 1, 1)

    def _amp(self, amp):
        return (self.device.type == "cuda") if amp is None else (amp and self.device.type == "cuda")

    # ---------- Quá trình thuận ----------
    def q_sample(self, x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        return self.bc(self.sqrt_abar, t) * x0 + self.bc(self.sqrt_1m_abar, t) * noise

    # ---------- Loss: L_simple ----------
    def loss(self, net, x0, t, amp=None):
        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self._amp(amp)):
            pred = net(xt, t)
        return F.mse_loss(pred.float(), noise)

    @torch.no_grad()
    def eval_loss(self, net, X, n_img=2000, t_lo=0, t_hi=None, bs=500, amp=None):
        """Loss trên tập (test) với t ~ U[t_lo, t_hi)."""
        t_hi = self.T if t_hi is None else t_hi
        was_training = net.training
        net.eval()
        ls = []
        for i in range(0, n_img, bs):
            x0 = X[i:i + bs]
            t = torch.randint(t_lo, t_hi, (x0.shape[0],), device=self.device)
            ls.append(self.loss(net, x0, t, amp).item())
        net.train(was_training)
        return float(np.mean(ls))

    # ---------- Lấy mẫu ancestral ----------
    @torch.no_grad()
    def p_sample_loop(self, net, n=None, x_t=None, t_start=None, record=(), sigma="beta", amp=None,
                      clip_x0=False):
        """
        n: số ảnh (nếu x_t=None thì bắt đầu từ nhiễu thuần); x_t, t_start: điểm bắt đầu tùy chọn.
        record: các chỉ số t cần lưu (x_t, x0_hat). sigma: 'beta' (sigma^2=beta_t) hoặc 'tilde'.
        clip_x0: True -> kẹp x0_hat vào [-1,1] rồi tính trung bình posterior (cách lấy mẫu của notebook LSUN).
        Trả về (ảnh trong [-1,1], dict các bước đã ghi).
        """
        t_start = self.T - 1 if t_start is None else t_start
        x = (torch.randn(n, self.channels, self.img_size, self.img_size, device=self.device)
             if x_t is None else x_t.clone())
        rec = {}
        for i in range(t_start, -1, -1):
            t = torch.full((x.shape[0],), i, device=self.device, dtype=torch.long)
            with torch.autocast("cuda", dtype=torch.float16, enabled=self._amp(amp)):
                eps = net(x, t).float()
            if clip_x0 or i in record:
                x0_hat = ((x - self.sqrt_1m_abar[i] * eps) / self.sqrt_abar[i]).clamp(-1, 1)
            if clip_x0:
                mean = self.post_c0[i] * x0_hat + self.post_ct[i] * x
            else:
                mean = (x - self.betas[i] / self.sqrt_1m_abar[i] * eps) / self.sqrt_alphas[i]
            if i in record:
                rec[i] = (x.clamp(-1, 1).cpu(), x0_hat.cpu())
            if i > 0:
                var = self.betas[i] if sigma == "beta" else self.post_var[i]
                x = mean + var.sqrt() * torch.randn_like(x)
            else:
                x = mean                       # bước cuối: không thêm nhiễu
        return x.clamp(-1, 1), rec