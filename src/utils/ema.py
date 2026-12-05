import copy

import torch


class EMA:
    def __init__(self, net, decay):
        self.m = copy.deepcopy(net).eval().requires_grad_(False)   # mô hình EMA (dùng để sinh ảnh)
        self.decay = decay

    @torch.no_grad()
    def update(self, net, step):
        d = min(self.decay, (1 + step) / (10 + step))
        for pe, p in zip(self.m.parameters(), net.parameters()):
            pe.lerp_(p, 1 - d)