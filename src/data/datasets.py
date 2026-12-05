import glob
import os

import numpy as np
import torch


def find_cifar_root(hint: str = ""):
    """Trả về thư mục CHA của 'cifar-10-batches-py' (hint, rồi /kaggle/input), không thấy thì None."""
    if hint and os.path.isdir(os.path.join(hint, "cifar-10-batches-py")):
        return hint
    hits = glob.glob("/kaggle/input/**/cifar-10-batches-py", recursive=True)
    return os.path.dirname(hits[0]) if hits else None


def load_cifar10(data_root: str = "", download_dir: str = "data") -> dict:
    """Trả về dict: train_u8/test_u8 (N,32,32,3 uint8), y_train, y_test, class_names, root."""
    import torchvision
    root = find_cifar_root(data_root)
    download = root is None
    if download:
        root = data_root or download_dir
        print("Không thấy CIFAR-10 có sẵn, tải bằng torchvision ->", root)
    else:
        print("Dùng CIFAR-10 tại:", root)
    try:
        train_ds = torchvision.datasets.CIFAR10(root=root, train=True, download=download)
        test_ds = torchvision.datasets.CIFAR10(root=root, train=False, download=download)
    except Exception as e:
        raise RuntimeError("Không nạp được CIFAR-10 (bật Internet hoặc Add Data). Chi tiết: " + repr(e))
    return dict(root=root, train_u8=train_ds.data, test_u8=test_ds.data,
                y_train=np.array(train_ds.targets), y_test=np.array(test_ds.targets),
                class_names=train_ds.classes)


def to_tensor_m11(u8: np.ndarray) -> torch.Tensor:
    """uint8 NHWC -> float NCHW trong [-1, 1]."""
    return torch.from_numpy(u8).permute(0, 3, 1, 2).float().div(127.5).sub(1.0)


def to_nchw_u8(u8: np.ndarray) -> torch.Tensor:
    """uint8 NHWC (numpy) -> uint8 NCHW (tensor), dạng torch-fidelity cần."""
    return torch.from_numpy(u8).permute(0, 3, 1, 2).contiguous()


def batch_iter(X: torch.Tensor, bs: int):
    """Lặp vô hạn các batch từ X (đã nằm trên GPU), lật ngang ngẫu nhiên 50%."""
    N = X.shape[0]
    while True:
        perm = torch.randperm(N, device=X.device)
        for i in range(0, N - bs + 1, bs):
            x = X[perm[i:i + bs]]
            flip = torch.rand(bs, device=X.device) < 0.5
            yield torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)