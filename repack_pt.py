"""Đóng gói lại các file .pt bị giải nén nhầm (thư mục chứa data.pkl, data/, version, ...) thành file .pt.

Chạy từ thư mục gốc dự án:
    python repack_pt.py                 # quét weight/ (cifar_weight, lsun_weight, ...)
    python repack_pt.py <thư_mục> ...   # hoặc chỉ định từng thư mục đã giải nén

Với thư mục tên X hoặc X.pt, kết quả là file X.pt cùng chỗ. Thư mục gốc không bị xóa mà được đổi tên
thành <tên>_unpacked (xóa tay khi chắc chắn file .pt chạy được).
"""

import os
import sys
import zipfile
from pathlib import Path


def entry_order(rel: str):
    # theo thứ tự của torch.save: data.pkl đầu, version cuối, còn lại theo tên
    return (rel != "data.pkl", rel == "version", rel)


def repack(d: Path) -> Path:
    stem = d.name[:-3] if d.name.endswith(".pt") else d.name
    dst = d.with_name(stem + ".pt")
    if dst.is_file():
        print(f"bỏ qua (đã có file {dst})")
        return dst
    if dst.exists():                          # thư mục trùng tên với file đích: đổi tên nó đi trước
        moved = d.with_name(d.name + "_unpacked")
        d.rename(moved)
        d = moved
    files = sorted((Path(dp, f) for dp, _, fs in os.walk(d) for f in fs),
                   key=lambda p: entry_order(p.relative_to(d).as_posix()))
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as z:       # không nén, đúng định dạng PyTorch
        for p in files:
            z.write(p, f"{stem}/{p.relative_to(d).as_posix()}")
    print(f"đã tạo {dst} ({dst.stat().st_size / 1e6:.1f} MB); thư mục gốc còn ở {d}")
    return dst


def verify(path: Path):
    try:
        import torch
    except ImportError:
        print("  (không có torch, bỏ qua kiểm tra nạp)")
        return
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ck.get("cfg", {})
        kind = "LSUN" if "resolution" in cfg else ("CIFAR" if "img_size" in cfg else "?")
        print(f"  nạp OK: khóa={list(ck)} bước={ck.get('step')} loại={kind}")
    except Exception as e:
        print(f"  LỖI khi nạp {path}: {e!r}")


def main():
    args = [Path(a) for a in sys.argv[1:]] or [Path("weight")]
    dirs = []
    for a in args:
        if (a / "data.pkl").exists():
            dirs.append(a)
        else:
            dirs += sorted(p.parent for p in a.rglob("data.pkl"))
    dirs = [d for d in dirs if not d.name.endswith("_unpacked")]       # bản gốc đã đóng gói rồi, không làm lại
    if not dirs:
        print("Không thấy thư mục nào chứa data.pkl.")
    for d in dirs:
        verify(repack(d))


if __name__ == "__main__":
    main()