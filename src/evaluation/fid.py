"""FID / Inception Score bằng torch-fidelity (pip install torch-fidelity).

Trong notebook:
    from src.evaluation.fid import load_chunks, fid_by_size, extrapolate_fid
    from src.data.datasets import load_cifar10, to_nchw_u8
    gen = load_chunks('/kaggle/working/gen')                       # uint8 (N,3,32,32)
    real = to_nchw_u8(load_cifar10()['train_u8'])                  # FID so với toàn bộ tập train
    res = fid_by_size(gen, real, sizes=(5000, 10000))
"""

import argparse
import glob
import json

import numpy as np
import torch


class U8Images(torch.utils.data.Dataset):
    """torch-fidelity nhận Dataset trả về tensor uint8 (3,H,W)."""

    def __init__(self, x):
        self.x = x

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i]


def load_chunks(chunk_dir: str, shuffle_seed: int = 0) -> torch.Tensor:
    """Gộp các file .npy do `src.sample` tạo ra, rồi trộn ngẫu nhiên (để tập con không lệch theo nguồn)."""
    files = sorted(glob.glob(f"{chunk_dir}/*.npy"))
    assert files, f"Không có file .npy trong {chunk_dir}"
    gen = torch.cat([torch.from_numpy(np.load(f)) for f in files])
    perm = torch.randperm(len(gen), generator=torch.Generator().manual_seed(shuffle_seed))
    return gen[perm]


def calc_metrics(gen_u8, real_u8, cuda=True, isc=True, batch_size=500) -> dict:
    import torch_fidelity               # nhập muộn: chỉ cần khi thật sự tính FID
    r = torch_fidelity.calculate_metrics(
        input1=U8Images(gen_u8), input2=U8Images(real_u8),
        cuda=cuda, isc=isc, fid=True, isc_splits=10, batch_size=batch_size, verbose=False)
    out = dict(FID=float(r["frechet_inception_distance"]), N=len(gen_u8))
    if isc:
        out.update(IS=float(r["inception_score_mean"]), IS_std=float(r["inception_score_std"]))
    return out


def fid_by_size(gen_u8, real_u8, sizes=(5000, 10000, 20000), **kw) -> dict:
    N = len(gen_u8)
    sizes = sorted({s for s in sizes if s < N} | {N})
    res = {}
    for s in sizes:
        res[s] = calc_metrics(gen_u8[:s], real_u8, **kw)
        print(f"N={s:6d}  FID={res[s]['FID']:.2f}", flush=True)
    return res


def extrapolate_fid(res: dict):
    """Ước lượng FID khi N -> vô cùng bằng FID(N) = a + b/N (cần >= 3 kích thước). Chỉ là ước lượng."""
    ns = np.array(sorted(res))
    if len(ns) < 3:
        return None
    fids = np.array([res[n]["FID"] for n in ns])
    b, a = np.polyfit(1.0 / ns, fids, 1)
    return float(a)


def main():
    from src.data.datasets import load_cifar10, to_nchw_u8
    p = argparse.ArgumentParser()
    p.add_argument("--gen-dir", required=True)
    p.add_argument("--data-root", default="")
    p.add_argument("--sizes", type=int, nargs="+", default=[5000, 10000])
    p.add_argument("--out", default="fid_results.json")
    a = p.parse_args()

    gen = load_chunks(a.gen_dir)
    real = to_nchw_u8(load_cifar10(a.data_root)["train_u8"])
    res = fid_by_size(gen, real, tuple(a.sizes))
    json.dump(dict(n_images=len(gen), by_N={str(k): v for k, v in res.items()},
                   fid_extrapolated=extrapolate_fid(res)), open(a.out, "w"), indent=1)
    print("Đã lưu", a.out)


if __name__ == "__main__":
    main()