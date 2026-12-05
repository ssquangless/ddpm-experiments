import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim):
    """Sin/cos embedding, t: (B,) long -> (B, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device).float() / (half - 1))
    args = t.float()[:, None] * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=-1)

def vs_init_(w, scale, fan_in, fan_out):
    """variance-scaling (fan_avg, uniform); scale = 0 -> trọng số gần 0."""
    scale = 1e-10 if scale == 0 else scale
    limit = math.sqrt(3.0 * scale / ((fan_in + fan_out) / 2.0))
    with torch.no_grad(): w.uniform_(-limit, limit)

class Conv(nn.Conv2d):
    def __init__(self, cin, cout, k=3, stride=1, init_scale=1.0):
        super().__init__(cin, cout, k, stride=stride, padding=(k // 2 if stride == 1 else 0))
        vs_init_(self.weight, init_scale, k * k * cin, k * k * cout); nn.init.zeros_(self.bias)
        self.stride2 = stride == 2
    def forward(self, x):
        if self.stride2: x = F.pad(x, (0, 1, 0, 1))      # padding 'same' cho conv stride 2: thêm 1 pixel ở cuối
        return super().forward(x)

class Dense(nn.Linear):
    def __init__(self, cin, cout, init_scale=1.0):
        super().__init__(cin, cout)
        vs_init_(self.weight, init_scale, cin, cout); nn.init.zeros_(self.bias)

def GN(c): return nn.GroupNorm(32, c, eps=1e-6)

class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, tdim, dropout):
        super().__init__()
        self.n1 = GN(in_ch);  self.c1 = Conv(in_ch, out_ch)
        self.t_proj = Dense(tdim, out_ch)
        self.n2 = GN(out_ch); self.drop = nn.Dropout(dropout)
        self.c2 = Conv(out_ch, out_ch, init_scale=0.0)
        self.skip = Conv(in_ch, out_ch, k=1) if in_ch != out_ch else nn.Identity()
    def forward(self, x, temb):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.t_proj(F.silu(temb))[:, :, None, None]
        h = self.c2(self.drop(F.silu(self.n2(h))))
        return h + self.skip(x)

class Attn(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.n = GN(ch)
        self.q, self.k, self.v = Conv(ch, ch, k=1), Conv(ch, ch, k=1), Conv(ch, ch, k=1)
        self.proj = Conv(ch, ch, k=1, init_scale=0.0)
    def forward(self, x):
        B, C, H, W = x.shape
        h = self.n(x)
        q, k, v = [m(h).reshape(B, 1, C, H * W).transpose(2, 3) for m in (self.q, self.k, self.v)]   # (B,1,HW,C)
        o = F.scaled_dot_product_attention(q, k, v).transpose(2, 3).reshape(B, C, H, W)
        return x + self.proj(o)

class Downsample(nn.Module):
    def __init__(self, ch): super().__init__(); self.c = Conv(ch, ch, stride=2)
    def forward(self, x): return self.c(x)

class Upsample(nn.Module):
    def __init__(self, ch): super().__init__(); self.c = Conv(ch, ch)
    def forward(self, x): return self.c(F.interpolate(x, scale_factor=2, mode="nearest"))

class UNet(nn.Module):
    def __init__(self, ch=128, ch_mult=(1, 2, 2, 2), n_res=2, attn_res=(16,), dropout=0.1, img_res=32):
        super().__init__()
        self.ch = ch; tdim = ch * 4
        self.temb = nn.Sequential(Dense(ch, tdim), nn.SiLU(), Dense(tdim, tdim))
        self.inc = Conv(3, ch)

        self.down = nn.ModuleList(); chans = [ch]; cur = ch; res = img_res
        for i, m in enumerate(ch_mult):
            for _ in range(n_res):
                blk = nn.ModuleList([ResBlock(cur, ch * m, tdim, dropout)]); cur = ch * m
                if res in attn_res: blk.append(Attn(cur))
                self.down.append(blk); chans.append(cur)
            if i != len(ch_mult) - 1:
                self.down.append(nn.ModuleList([Downsample(cur)])); chans.append(cur); res //= 2

        self.mid = nn.ModuleList([ResBlock(cur, cur, tdim, dropout), Attn(cur), ResBlock(cur, cur, tdim, dropout)])

        self.up = nn.ModuleList()
        for i, m in reversed(list(enumerate(ch_mult))):
            for _ in range(n_res + 1):
                blk = nn.ModuleList([ResBlock(cur + chans.pop(), ch * m, tdim, dropout)]); cur = ch * m
                if res in attn_res: blk.append(Attn(cur))
                self.up.append(blk)
            if i != 0:
                self.up.append(nn.ModuleList([Upsample(cur)])); res *= 2

        self.out = nn.Sequential(GN(cur), nn.SiLU(), Conv(cur, 3, init_scale=0.0))

    def forward(self, x, t):
        temb = self.temb(timestep_embedding(t, self.ch))
        h = self.inc(x); hs = [h]
        for blk in self.down:
            if isinstance(blk[0], Downsample):
                h = blk[0](h)
            else:
                h = blk[0](h, temb)
                for l in blk[1:]: h = l(h)
            hs.append(h)
        h = self.mid[0](h, temb); h = self.mid[1](h); h = self.mid[2](h, temb)
        for blk in self.up:
            if isinstance(blk[0], Upsample):
                h = blk[0](h)
            else:
                h = blk[0](torch.cat([h, hs.pop()], 1), temb)
                for l in blk[1:]: h = l(h)
        return self.out(h)


def build_model(cfg):
    """Dựng UNet từ cấu hình (CFG hoặc dict có các khóa ch, ch_mult, n_res, attn_res, dropout, img_size)."""
    g = (lambda k, d=None: getattr(cfg, k, d)) if not isinstance(cfg, dict) else (lambda k, d=None: cfg.get(k, d))
    return UNet(g("ch"), tuple(g("ch_mult")), g("n_res"), tuple(g("attn_res")), g("dropout"), g("img_size", 32))


if __name__ == "__main__":
    from src.config import CFG
    cfg = CFG()
    net = build_model(cfg)
    x = torch.randn(2, 3, cfg.img_size, cfg.img_size)
    t = torch.randint(0, cfg.T, (2,))
    print("Output shape:", tuple(net(x, t).shape))
    print("Params      :", f"{sum(p.numel() for p in net.parameters()):,}")