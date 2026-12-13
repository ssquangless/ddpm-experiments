# Denoising Diffusion Probabilistic Models

## Tái lập thực nghiệm DDPM dưới ngân sách GPU hạn chế (CIFAR-10 và LSUN Church)

| | |
|---|---|
| Tên học phần | Các Hệ Thống Thông Minh |
| Lớp học phần | 22NH_15 |
| Đề tài (bài báo gốc) | Ho, Jain, Abbeel. *Denoising Diffusion Probabilistic Models* (DDPM), NeurIPS 2020. [arXiv:2006.11239](https://arxiv.org/abs/2006.11239) |
| Trường / Khoa | Khoa Công nghệ Thông tin, Trường Đại học Bách khoa – Đại học Đà Nẵng |

### Thành viên nhóm

| Họ và tên | GitHub ID | Phụ trách |
|---|---|---|
| Lê Văn Quang | ssquangless | Đề xuất & thiết kế thí nghiệm, triển khai code & đánh giá |
| Nguyễn Minh Tuệ | minhtuenguyen10 | triển khai code & đánh giá, tổng hợp kết quả |

> GitHub ID dùng để theo dõi đóng góp mã (commit) của từng thành viên. Mỗi người nên commit bằng đúng tài khoản của mình.

## 1. Mục tiêu

Nhóm tự cài đặt lại DDPM và huấn luyện bằng GPU Tesla T4 miễn phí của Kaggle, rồi so sánh FID với bài báo gốc và diễn giải nguyên nhân chênh lệch (ngân sách huấn luyện và cách đo). Hai thực nghiệm:

| | CIFAR-10 | LSUN Church |
|---|---|---|
| Độ phân giải | 32×32 (như bài báo) | 128×128 (bài báo: 256×256) |
| Mô hình | U-Net 35.75M tham số (như bài báo) | U-Net 27.8M tham số (bài báo: 114M) |
| Số bước huấn luyện | 160 nghìn (bài báo: 800 nghìn) | 160 nghìn (bài báo: 1.2 triệu) |
| Phần cứng | 1× T4 | 2× T4 (DDP) |
| Lấy mẫu khi đánh giá FID | tổ tiên 1000 bước (như bài báo) | DDIM 50 bước |
| Mốc đánh giá (EMA) | 65925, 105925, 138741, 160000 | 40000, 80000, 120000, 160000 |

Báo cáo đầy đủ (định dạng IMRaD) và slide nằm trong bản nộp; README này chỉ hướng dẫn mã nguồn.

## 2. Kết quả chính

FID (thấp hơn là tốt hơn), mốc cuối 160000 bước:

| Bộ dữ liệu | N = 5000 ảnh | N = 10000 ảnh | Bài báo gốc (N = 50000) |
|---|---|---|---|
| CIFAR-10 | 9.41 | 6.94 (ngoại suy N→∞: ≈ 4.42) | 3.17 |
| LSUN Church 128×128 (DDIM 50 bước) | 40.91 | 39.79 (ngoại suy N→∞: ≈ 38.69) | 7.89 (256×256, 1000 bước) |

Lưu ý: FID phụ thuộc cỡ mẫu nên không so trực tiếp được với con số tính trên 50000 ảnh. FID của LSUN đo bằng DDIM 50 bước ở 128×128 nên chỉ dùng để so giữa các mốc của cùng cấu hình, không đặt cạnh 7.89. Chi tiết phân tích xem báo cáo.

## 3. Cấu trúc dự án

```
.
├── README.md
├── requirements.txt
├── print_tree.py              # in cây thư mục
├── repack_pt.py               # đóng gói lại file .pt bị giải nén nhầm (xem mục 5)
├── src/                       # mã nguồn dạng module
│   ├── config.py              # siêu tham số, đường dẫn (CIFAR-10)
│   ├── train.py               # vòng huấn luyện CIFAR-10 (nhiều phiên, có checkpoint)
│   ├── sample.py              # sinh ảnh CIFAR-10 từ checkpoint
│   ├── deploy.py              # demo trên máy cá nhân: sinh ảnh CIFAR-10 và LSUN Church vào img/
│   ├── data/datasets.py       # nạp dữ liệu CIFAR-10
│   ├── diffusion/
│   │   ├── schedule.py        # lịch beta, alpha, alpha_bar
│   │   └── gaussian_diffusion.py   # q(x_t|x_0), L_simple, lấy mẫu tổ tiên (tùy chọn clip_x0 cho LSUN)
│   ├── models/
│   │   ├── unet.py            # U-Net dự đoán nhiễu epsilon (CIFAR-10, 32×32)
│   │   └── lsun_unet.py       # U-Net của LSUN Church (128×128), khớp tên tham số với notebook huấn luyện
│   ├── evaluation/fid.py      # tính FID/IS
│   └── utils/                 # checkpoint.py, ema.py, common.py
├── weight/                    # trọng số EMA tải từ Kaggle (dung lượng lớn, không nằm trong repo)
│   ├── cifar_weight/          # ema_step160000.pt của CIFAR-10
│   └── lsun_weight/           # ema_step160000.pt của LSUN Church
├── img/                       # ảnh do src/deploy.py sinh ra
│   ├── cifar10_00.png ... cifar10_04.png, cifar10_grid.png
│   └── lsun_church_00.png ... lsun_church_04.png, lsun_church_grid.png
├── data/                      # CIFAR-10 tải về khi chạy
├── runs/                      # đầu ra khi chạy thử huấn luyện (quick_test)
└── notebooks/
    ├── cifa10/                # notebook chạy CIFAR-10 trên Kaggle
    ├── lsun/                  # LSUN: phiên huấn luyện 1 và 2
    └── lsun_church/           # LSUN: phiên huấn luyện 3 và 4, đánh giá FID
```

### Source Code và triển khai mô hình

**CIFAR-10:** Mã nguồn trong thư mục `src/` hỗ trợ chạy mô hình sinh trên máy cá nhân sau khi đã có trọng số huấn luyện (`src/deploy.py`, xem mục 5). Quá trình huấn luyện được thực hiện trên Kaggle thông qua việc gọi mã nguồn từ GitHub. Các notebook Kaggle cho phép điều chỉnh các siêu tham số. Xem chi tiết tại [03-finetune-cifar-10.ipynb](notebooks/cifa10/03-finetune-cifar-10.ipynb). Điều này có thể giúp huấn luyện mô hình trên các GPU của nền tảng khác, khi có kinh phí.

**LSUN:** Việc huấn luyện dùng notebook tự chứa: các hàm và kiến trúc cần thiết được định nghĩa trực tiếp trong các notebook huấn luyện tương ứng. Việc dùng Kaggle gọi mã nguồn qua GitHub như CIFAR để huấn luyện LSUN chưa được thử nghiệm. Riêng bước triển khai (demo), kiến trúc U-Net của LSUN được sao lại thành `src/models/lsun_unet.py` (giữ nguyên tên tham số để nạp được trọng số đã huấn luyện) và được `src/deploy.py` gọi.

## Các notebook trong notebooks được thiết lập để chạy trên nền tảng kaggle, để sử dụng gpu miễn phí với thời gian dài.

`notebooks/cifa10/` (dùng mã trong `src/`):

| Notebook | Nội dung |
|---|---|
| `01_train_cifa10.ipynb` | Huấn luyện thử / phiên đầu |
| `02-train-cifar10-full.ipynb` | Huấn luyện cấu hình đầy đủ |
| `03-finetune-cifar-10.ipynb`, `04-finetune-cifar-10.ipynb` | Các phiên huấn luyện tiếp từ checkpoint |
| `01-fid-eval.ipynb`, `04-fid-eval-cifar-10.ipynb` | Sinh ảnh và tính FID/IS theo mốc, theo cỡ mẫu, chạy sau các phiên huấn luyện tương ứng ví dụ 04-fid-eval-cifar-10.ipynb chỉ chạy sau khi hoàn thành,04-finetune-cifar-10.ipynb và add input notebook này vào |


`notebooks/lsun/` và `notebooks/lsun_church/`: LSUN không dùng `src/` để huấn luyện. Mỗi notebook huấn luyện là một notebook duy nhất, tự chứa toàn bộ mã (U-Net, khuếch tán, huấn luyện DDP, EMA, checkpoint), chỉ cần copy sang Kaggle và chạy; huấn luyện kéo dài qua nhiều phiên liên tiếp:

| Notebook | Phiên / bước | Nội dung |
|---|---|---|
| `lsun/01-train-lsun-church.ipynb` | 0 → 43150 | Phiên 1 (`NEW_RUN = True`) |
| `lsun/02-finetune-lsun-church.ipynb` | 43150 → 84700 | Phiên 2 |
| `lsun_church/03-finetune-lsun-church.ipynb` | 84700 → 129050 | Phiên 3 |
| `lsun_church/04-finetune-lsun-church.ipynb` | 129050 → 171820 | Phiên 4 (báo cáo dùng mốc 160000) |
| `lsun_church/03-fid-eval-lsun-church.ipynb` | | Đánh giá FID các mốc 40000, 80000, 120000, 129050 |
| `lsun_church/04-fid-eval-lsun-church.ipynb` | | Đánh giá FID mốc 160000 (tái sử dụng ảnh các mốc 40000, 80000, 120000 của bản 03 sau khi kiểm tra khớp) |

## 4. Dữ liệu (dataset)

Dữ liệu không nằm trong repo (dung lượng lớn); mã tự tải khi chạy.

- **CIFAR-10:** 50000 ảnh train 32×32, tải tự động (`src/data/datasets.py`).
- **LSUN Church:** bản HuggingFace [tglcourse/lsun_church_train](https://huggingface.co/datasets/tglcourse/lsun_church_train) (119915 train + 6312 test = 126227 ảnh). Notebook gộp hai phần, cắt vuông ở giữa, thu về 128×128 bằng Lanczos và lưu thành `church128_full.npy` (chạy `--prepare` hoặc tự thực hiện ở phiên đầu). Cần bật Internet trong Kaggle.
- **Tập tham chiếu FID của LSUN:** 10000 ảnh giữ riêng (seed 0) để tính "sàn ảnh thật", 116227 ảnh còn lại làm tập tham chiếu.

## 5. Cài đặt và chạy

### Môi trường

Python 3.10+ và PyTorch có hỗ trợ CUDA. Trên Kaggle chỉ cần bật Accelerator GPU T4 ×2 (LSUN) hoặc GPU T4 (CIFAR-10) và Internet.

```bash
git clone https://github.com/ssquangless/ddpm-experiments.git
cd ddpm-experiments

# Tạo và kích hoạt môi trường ảo (khuyên dùng để tránh xung đột gói)
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate
```

### Cài đặt thư viện (tùy nhu cầu sử dụng)

- Nếu chỉ xem code hoặc chạy huấn luyện/đánh giá trên Kaggle: không cần cài đầy đủ thư viện nặng trên máy local để tiết kiệm dung lượng ổ cứng.
- Nếu chạy trực tiếp trên máy có GPU NVIDIA (ví dụ RTX 3050): cài `torch` và `torchvision` bản có hỗ trợ CUDA trước (tránh trường hợp `pip install -r requirements.txt` kéo nhầm bản `+cpu`), sau đó cài các gói còn lại:

```bash
# Cài torch & torchvision bản CUDA (chọn index tương ứng phiên bản CUDA của máy, ví dụ cu126)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# Cài các thư viện trong requirements.txt (torch, torchvision, numpy, tqdm, torch-fidelity...)
pip install -r requirements.txt
```

- Nếu chỉ cần cài tối thiểu hoặc chỉ tính FID:
  - Cài các gói cốt lõi (`torch`, `torchvision`, `numpy`, `tqdm`) theo hướng dẫn trên.
  - Chỉ cài thêm `torch-fidelity` khi cần chạy đánh giá chỉ số FID (`pip install torch-fidelity`).
- (Tùy chọn) Khi chạy thêm các notebook/thí nghiệm khác, nếu thiếu gói nào thì cài bổ sung theo nhu cầu (ví dụ `datasets`, `matplotlib`, `jupyter`...).

### Demo trên máy cá nhân: sinh ảnh CIFAR-10 và LSUN Church

`src/deploy.py` nạp trọng số EMA đã huấn luyện và sinh ảnh (mặc định 5 ảnh mỗi bộ) vào thư mục `img/`.

**Bước 1. Tải trọng số EMA.** Tải file `ema_step160000.pt` trong output của notebook đã huấn luyện trên Kaggle:

- CIFAR-10: https://www.kaggle.com/code/lehoangduong/04-finetune-cifar-10/output
- LSUN Church: https://www.kaggle.com/code/lehoangduong/04-finetune-lsun-church/output

Nếu hai liên kết trên có vấn đề (do nhóm dùng thêm tài khoản Kaggle của bạn), có thể tải trực tiếp qua Google Drive: https://drive.google.com/drive/folders/1U_IAIsfNllwnUKcmvg0SNG7RVkm9Oijn?usp=sharing

**Bước 2. Đặt vào thư mục `weight/`.** Giải nén file `.zip` tải về rồi đặt đúng chỗ:

```
weight/cifar_weight/ema_step160000.pt
weight/lsun_weight/ema_step160000.pt
```

Mỗi thư mục chỉ nên để một file `.pt` (hoặc chỉ định đường dẫn bằng `--cifar-ckpt` / `--lsun-ckpt`, xem bên dưới).

**Bước 3. Nếu `ema_step160000.pt` biến thành một thư mục** (bên trong có `data.pkl`, `data/`, `version`... do giải nén luôn cả file `.pt`, vốn bản thân nó cũng là một file zip), chạy từ thư mục gốc dự án:

```bash
python repack_pt.py
```

Script tự quét `weight/`, đóng gói lại thành file `.pt` chuẩn và thử nạp để kiểm tra. Thư mục gốc không bị xóa mà được đổi tên thành `*_unpacked` (xóa tay khi chắc chắn đã chạy được). Có thể chỉ định thư mục cụ thể: `python repack_pt.py weight/lsun_weight/ema_step160000.pt`.

**Bước 4. Chạy demo.** Từ thư mục gốc dự án:

```bash
python -m src.deploy                              # 5 ảnh CIFAR-10 + 5 ảnh LSUN Church
python -m src.deploy --only lsun --n 8 --seed 1   # chỉ LSUN Church, 8 ảnh, seed 1
```

| Tham số | Ý nghĩa | Mặc định |
|---|---|---|
| `--only {cifar,lsun}` | chỉ chạy một bộ dữ liệu | chạy cả hai |
| `--n` | số ảnh mỗi bộ | 5 |
| `--seed` | seed lấy mẫu | 0 |
| `--cifar-ckpt`, `--lsun-ckpt` | đường dẫn file trọng số, bỏ qua việc tự tìm trong `weight/` | tự tìm |
| `--device` | `cuda` hoặc `cpu` | `cuda` nếu có |

Kết quả nằm trong `img/`: `cifar10_00.png ...`, `lsun_church_00.png ...` (kích thước gốc) và `cifar10_grid.png`, `lsun_church_grid.png` (ảnh ghép; ảnh ghép CIFAR-10 được phóng to ×8 cho dễ nhìn).

Ghi chú:

- Demo dùng lấy mẫu tổ tiên 1000 bước (khác DDIM 50 bước dùng để đo FID của LSUN). LSUN 128×128 chạy lâu hơn CIFAR-10 nhiều (CIFAR-10 khoảng 30 giây cho 5 ảnh trong lần chạy thử của nhóm).
- Nếu có dòng "CẢNH BÁO: không có GPU", PyTorch đang là bản CPU. Kiểm tra bằng `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`; nếu phiên bản có đuôi `+cpu` thì gỡ và cài lại bản CUDA như ở phần cài đặt thư viện.
- Tự tìm trọng số theo thứ tự: CIFAR-10 `cifar_ema.pt`, `ddpm_ft_ckpt.pt`, `ddpm_ckpt.pt`; LSUN `ema.pt`, `last.pt`; nếu không có thì dùng file `.pt` duy nhất trong thư mục. Lỗi `PermissionError` khi nạp thường là do đường dẫn `.pt` vẫn là thư mục (xem Bước 3); lỗi `FileNotFoundError` là do thư mục trọng số trống hoặc đặt sai chỗ.

### CIFAR-10 (mã trong `src/`)

Trên Kaggle: tạo notebook, Add Input là output của phiên trước (chứa checkpoint), rồi chạy notebook tương ứng trong `notebooks/cifa10/`. Chạy tuần tự từ 01 → 02 → ... nếu huấn luyện thì không chạy các notebook `-fid-eval-cifar-10.ipynb`.


### LSUN Church (notebook duy nhất, nhiều phiên)

Tạo notebook Kaggle, Accelerator GPU T4 ×2, bật Internet.

Copy toàn bộ notebook huấn luyện vào, đặt các tham số ở đầu cell:

| Tham số | Ý nghĩa | Giá trị đã dùng |
|---|---|---|
| `NEW_RUN` | `True` chỉ ở phiên đầu; các phiên sau để `False` | |
| `SESSION_HOURS` | thời gian chạy tối đa mỗi phiên | 11.2 |
| `SEED`, `TOTAL_BS`, `LR` | phải giữ nguyên suốt các phiên | 0, 64, 1e-4 |
| `MICRO_BATCH` | batch mỗi GPU mỗi lần (giảm nếu hết bộ nhớ) | 32 |
| `MAX_STEPS` | số bước tối đa | 200000 |
| `SNAPSHOT_EVERY` | lưu `ema_step*.pt` mỗi bao nhiêu bước | 20000 |

Từ phiên 2 trở đi: Add Input là output của phiên trước (chứa `last.pt` và `manifest.json`); notebook tự tìm checkpoint mới nhất và huấn luyện tiếp.

Đầu ra mỗi phiên: `last.pt`, `ema.pt`, `ema_step*.pt`, `log.csv`, `probe.csv`, `preview_*.png`, `manifest.json`.

Sinh ảnh minh họa (lấy mẫu tổ tiên 1000 bước): chạy cell thứ hai ngay sau cell huấn luyện hoặc ở notebook riêng.

### Đánh giá FID

- **CIFAR-10**: `notebooks/cifa10/04-fid-eval-cifar-10.ipynb`; lấy mẫu tổ tiên 1000 bước, N = 5000 cho các mốc giữa và N = 10000 cho mốc cuối (tính FID ở N = 5000, 7500, 10000).
- **LSUN Church**: `notebooks/lsun_church/04-fid-eval-lsun-church.ipynb`. Add Input gồm (1) output của `04-finetune-lsun-church` (chứa `ema_step*.pt` và `ft_train.py`), (2) output của `03-fid-eval-lsun-church` (không bắt buộc, dùng lại ảnh các mốc giữa). Lấy mẫu DDIM 50 bước (η = 0, kẹp x0), cùng seed nhiễu ở mọi mốc.
- FID/IS tính bằng `torch-fidelity` 0.4.0 giữa ảnh sinh và tập tham chiếu ảnh thật. **Sàn ảnh thật** là FID giữa ảnh thật giữ riêng và tập tham chiếu cùng cỡ mẫu N.

## 6. Tái lập kết quả

- Seed huấn luyện: CIFAR-10 là 42; LSUN là 0. Seed sinh ảnh khi đánh giá: 20240 + chỉ số GPU.
- Huấn luyện chia nhiều phiên Kaggle: trọng số, EMA, trạng thái Adam và scaler được lưu cuối mỗi phiên rồi nạp lại.
- Kết quả có thể lệch nhẹ nếu đổi số GPU, phiên bản PyTorch hoặc phần cứng (huấn luyện fp16, DDP).
- Báo cáo ghi rõ các khác biệt so với bài báo gốc (độ phân giải, kích thước mô hình, số bước, learning rate của LSUN, bộ lấy mẫu DDIM).

## 7. Tham khảo

1. Ho, J., Jain, A., Abbeel, P. *Denoising Diffusion Probabilistic Models.* NeurIPS 2020.
2. Song, J., Meng, C., Ermon, S. *Denoising Diffusion Implicit Models.* ICLR 2021.
3. Heusel et al. *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium.* NeurIPS 2017 (FID).
4. Obukhov et al. *torch-fidelity.* v0.4.0.
5. Yu et al. *LSUN.* arXiv:1506.03365.