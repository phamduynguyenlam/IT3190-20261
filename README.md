# EAGLE

**EAGLE** (Entropy-Aware Gradient Learning for Exploration) là phương pháp học chủ động theo lô. Ở mỗi vòng, phương pháp giữ lại các mẫu có entropy dự đoán cao nhất, rồi dùng farthest-first trong không gian gradient giả của lớp phân loại cuối để chọn một lô đa dạng. Chỉ các mẫu được chọn mới được gán nhãn để huấn luyện vòng tiếp theo.

## Thành viên nhóm

| Họ và tên | MSSV |
| --- | --- |
| Phạm Duy Nguyên Lâm | 202400055 |
| Đinh Thái Sơn | 202416746 |
| Nguyễn Quý Trung | 202416756 |

**Giảng viên hướng dẫn:** PGS. TS. Thân Quang Khoát

## Cài đặt

Chạy từ thư mục gốc của repo với Python 3.11.

```powershell
python -m pip install -r requirements.txt
```

`--device auto` dùng CUDA nếu PyTorch hỗ trợ GPU, nếu không sẽ chạy trên CPU.

## Chạy EAGLE với seed 0

**MNIST** dùng MLP và tập ứng viên 500 mẫu. Bắt đầu với 100 nhãn, thêm 20 nhãn mỗi vòng và dừng ở 1.000 nhãn.

```powershell
python run.py --data MNIST --model mlp --top-k 500 --trunc 10000 --seed 0 --output results/mnist_eagle_seed0
```

**CIFAR-10** dùng ResNet, tăng cường dữ liệu và tập ứng viên 2.500 mẫu. Bắt đầu với 500 nhãn, thêm 500 nhãn mỗi vòng và dừng ở 5.000 nhãn.

```powershell
python run.py --data CIFAR10 --model resnet --top-k 2500 --trunc -1 --aug 1 --seed 0 --output results/cifar10_eagle_seed0
```

## Hai biến thể ablation

**Full-pool gradient** chọn bằng gradient trên toàn bộ tập chưa gán nhãn.

```powershell
python run.py --data MNIST --model mlp --top-k 10000 --trunc 10000 --sampling gradient --seed 0 --output results/mnist_ablation_fullpool_seed0
python run.py --data CIFAR10 --model resnet --top-k 50000 --trunc -1 --aug 1 --sampling gradient --seed 0 --output results/cifar10_ablation_fullpool_seed0
```

**Entropy + random** giữ bước lọc theo entropy rồi chọn ngẫu nhiên trong tập ứng viên.

```powershell
python run.py --data MNIST --model mlp --top-k 500 --trunc 10000 --sampling random --seed 0 --output results/mnist_ablation_random_seed0
python run.py --data CIFAR10 --model resnet --top-k 2500 --trunc -1 --aug 1 --sampling random --seed 0 --output results/cifar10_ablation_random_seed0
```

## Kết quả

Thư mục `--output` chứa `metrics.csv` với độ chính xác và thời gian từng vòng, cùng cấu hình và danh sách mẫu đã chọn. Để tiếp tục lần chạy bị gián đoạn, giữ nguyên cấu hình và thêm `--resume` trỏ đến `checkpoint.pt` của lần chạy đó.
