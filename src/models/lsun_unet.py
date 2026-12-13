"""UNet cho LSUN-church 128x128 (khớp từng tên tham số với notebook 01-train-lsun-church).

Tên module (down/up -> block/attn/downsample/upsample, norm1, conv1, temb_proj, nin_shortcut,
proj_out ...) phải giữ nguyên để nạp được state_dict; vì vậy không dùng chung ResBlock/Attn của
unet.py (tên khác). Các lớp nền (Conv, Dense, GN, timestep_embedding) thì dùng chung.

Dùng:
    from src.models.lsun_unet import load_lsun_ema_model
    net, cfg, step = load_lsun_ema_model("weight/lsun_weight/ema.pt", "cuda")
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.unet import GN, Conv, Dense, timestep_embedding
from src.utils.checkpoint import load_checkpoint


class ResBlock(nn.Module):
    def __init__(self, cin, cout, temb_ch, dropout):
        super().__init__()
        self.norm1 = GN(cin)
        self.conv1 = Conv(cin, cout)
        self.temb_proj = Dense(temb_ch, cout)
        self.norm2 = GN(cout)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = Conv(cout, cout, init_scale=0.0)
        self.nin_shortcut = Conv(cin, cout, k=1) if cin != cout else None

    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.temb_proj(F.silu(temb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        if self.nin_shortcut is not None:
            x = self.nin_shortcut(x)
        return x + h


class AttnBlock(nn.Module):
    """Self-attention một đầu, kích thước đầu = C."""

    def __init__(self, c):
        super().__init__()
        self.norm = GN(c)
        self.q, self.k, self.v = Conv(c, c, k=1), Conv(c, c, k=1), Conv(c, c, k=1)
        self.proj_out = Conv(c, c, k=1, init_scale=0.0)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)
        q, k, v = [m(h).reshape(B, 1, C, H * W).transpose(2, 3) for m in (self.q, self.k, self.v)]
        o = F.scaled_dot_product_attention(q, k, v).transpose(2, 3).reshape(B, C, H, W)
        return x + self.proj_out(o)


class Downsample(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = Conv(c, c, stride=2)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = Conv(c, c)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class UNetLSUN(nn.Module):
    def __init__(self, ch=64, ch_mult=(1, 2, 2, 4, 4), num_res_blocks=2, attn_resolutions=(16,),
                 dropout=0.0, resolution=128, in_ch=3, out_ch=3):
        super().__init__()
        self.ch, self.num_res, self.num_res_blocks = ch, len(ch_mult), num_res_blocks
        temb_ch = ch * 4
        self.temb_dense0 = Dense(ch, temb_ch)
        self.temb_dense1 = Dense(temb_ch, temb_ch)
        self.conv_in = Conv(in_ch, ch)

        self.down = nn.ModuleList()
        hs_ch, cur, res = [ch], ch, resolution
        for lvl in range(self.num_res):
            blocks, attns = nn.ModuleList(), nn.ModuleList()
            for _ in range(num_res_blocks):
                blocks.append(ResBlock(cur, ch * ch_mult[lvl], temb_ch, dropout))
                cur = ch * ch_mult[lvl]
                attns.append(AttnBlock(cur) if res in attn_resolutions else nn.Identity())
                hs_ch.append(cur)
            level = nn.Module()
            level.block, level.attn = blocks, attns
            if lvl != self.num_res - 1:
                level.downsample = Downsample(cur)
                hs_ch.append(cur)
                res //= 2
            self.down.append(level)

        self.mid_block1 = ResBlock(cur, cur, temb_ch, dropout)
        self.mid_attn = AttnBlock(cur)
        self.mid_block2 = ResBlock(cur, cur, temb_ch, dropout)

        self.up = nn.ModuleList()
        for lvl in reversed(range(self.num_res)):
            blocks, attns = nn.ModuleList(), nn.ModuleList()
            for _ in range(num_res_blocks + 1):
                blocks.append(ResBlock(cur + hs_ch.pop(), ch * ch_mult[lvl], temb_ch, dropout))
                cur = ch * ch_mult[lvl]
                attns.append(AttnBlock(cur) if res in attn_resolutions else nn.Identity())
            level = nn.Module()
            level.block, level.attn = blocks, attns
            if lvl != 0:
                level.upsample = Upsample(cur)
                res *= 2
            self.up.insert(0, level)          # chỉ số == level
        assert not hs_ch

        self.norm_out = GN(cur)
        self.conv_out = Conv(cur, out_ch, init_scale=0.0)

    def forward(self, x, t):
        temb = self.temb_dense1(F.silu(self.temb_dense0(timestep_embedding(t, self.ch))))

        hs = [self.conv_in(x)]
        for lvl in range(self.num_res):
            level = self.down[lvl]
            for i in range(self.num_res_blocks):
                h = level.attn[i](level.block[i](hs[-1], temb))
                hs.append(h)
            if lvl != self.num_res - 1:
                hs.append(level.downsample(hs[-1]))

        h = hs[-1]
        h = self.mid_block2(self.mid_attn(self.mid_block1(h, temb)), temb)

        for lvl in reversed(range(self.num_res)):
            level = self.up[lvl]
            for i in range(self.num_res_blocks + 1):
                h = level.attn[i](level.block[i](torch.cat([h, hs.pop()], dim=1), temb))
            if lvl != 0:
                h = level.upsample(h)
        return self.conv_out(F.silu(self.norm_out(h)))


def build_lsun_model(cfg: dict) -> UNetLSUN:
    """Dựng UNet từ cfg lưu trong checkpoint (ema.pt / last.pt): ch, ch_mult, num_res_blocks,
    attn_resolutions, dropout, resolution. Các khóa khác (seed, lr, ...) bị bỏ qua."""
    return UNetLSUN(ch=cfg["ch"], ch_mult=tuple(cfg["ch_mult"]), num_res_blocks=cfg["num_res_blocks"],
                    attn_resolutions=tuple(cfg["attn_resolutions"]), dropout=cfg["dropout"],
                    resolution=cfg["resolution"])


def load_lsun_ema_model(path, device="cpu"):
    """Trả về (net, cfg_dict, step) với trọng số EMA. Dùng được cho cả ema.pt lẫn last.pt."""
    ck = load_checkpoint(path, "cpu")
    net = build_lsun_model(ck["cfg"])
    net.load_state_dict(ck["ema"])            # strict: sai tên/kích thước sẽ báo lỗi ngay
    return net.to(device).eval(), ck["cfg"], ck["step"]