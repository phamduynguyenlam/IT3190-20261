"""Generate the self-contained Kaggle experiment notebook (stdlib only)."""
import json
from pathlib import Path


def md(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": source.splitlines(keepends=True)}


cells = [md("""# CIFAR-10: EAGLE và hai ablation, 5 seed

Chạy **EAGLE (entropy top-2500 + gradient)**, **full-pool gradient** và **entropy top-2500 + random**, seed 0–4. Mỗi run bắt đầu với 500 nhãn, chọn 500/vòng, kết thúc ở 5.000 nhãn. Cùng ResNet, augmentation, learning rate và số epoch như config baseline CIFAR đã lưu.

**Trước khi chạy:** bật GPU trong Kaggle; bật Internet để tải CIFAR-10 và clone repo, hoặc gắn source và dữ liệu CIFAR-10 dưới dạng Kaggle Dataset. Nếu dùng source gắn kèm, source phải là phiên bản hiện tại có `--sampling` và `--prior`. Kết quả nằm trong `/kaggle/working/cifar10_experiments`.

15 run có thể vượt thời gian một phiên Kaggle, đặc biệt full-pool. Mỗi vòng có checkpoint; để tiếp tục qua phiên, lưu output thành Kaggle Dataset, gắn Dataset đó vào phiên mới và đặt `RESTORE_FROM`. Chỉ khôi phục checkpoint đáng tin cậy. Notebook không tự lưu output sang phiên khác.
"""), code("""from pathlib import Path
import os, csv, json, shutil, subprocess, sys, time
import torch

# Để trống để clone GitHub. Nếu gắn source dưới Input, nhập thư mục chứa run.py.
SOURCE_DIR = None  # ví dụ: '/kaggle/input/my-source/project-mldm'
REPO_URL = 'https://github.com/phamduynguyenlam/IT3190.20261.git'
REPO_REF = 'main'
PROJECT = Path('/kaggle/working/project-mldm')
RESULTS = Path('/kaggle/working/cifar10_experiments')
DATA = Path('/kaggle/working/data')
RESTORE_FROM = None  # ví dụ: '/kaggle/input/my-previous-output/cifar10_experiments'
SEEDS = [0, 1, 2, 3, 4]
# Có thể chạy từng nhóm hoặc từng seed trong các phiên khác nhau.
METHODS = ['entropy_top2500_gradient', 'gradient_fullpool', 'entropy_top2500_random']

assert torch.cuda.is_available(), 'Hãy bật GPU trong Settings của Kaggle.'
print('GPU:', torch.cuda.get_device_name(0), '| PyTorch:', torch.__version__)
"""), code("""if SOURCE_DIR:
    source = Path(SOURCE_DIR)
    if not (source / 'run.py').is_file():
        raise FileNotFoundError(f'Không tìm thấy run.py trong {source}')
    if not PROJECT.exists():
        shutil.copytree(source, PROJECT, ignore=shutil.ignore_patterns('.git', 'data', 'results', '__pycache__'))
    else:
        print('Dùng project đã có:', PROJECT)
else:
    if not (PROJECT / '.git').is_dir():
        subprocess.run(['git', 'clone', REPO_URL, str(PROJECT)], check=True)
    subprocess.run(['git', '-C', str(PROJECT), 'checkout', '--detach', REPO_REF], check=True)
    subprocess.run(['git', '-C', str(PROJECT), 'rev-parse', 'HEAD'], check=True)

subprocess.run([sys.executable, str(PROJECT / 'run.py'), '--help'], cwd=PROJECT, check=True)
if "alg='EAGLE'" not in (PROJECT / 'run.py').read_text(encoding='utf-8'):
    raise RuntimeError('Source chưa có tên EAGLE. Hãy dùng SOURCE_DIR mới hoặc đẩy commit lên GitHub.')
"""), md("""## Dữ liệu CIFAR-10

Nếu có Internet, torchvision sẽ tải dataset tự động. Nếu không, gắn dataset chứa thư mục `cifar-10-batches-py` (gồm `data_batch_1` … `data_batch_5`, `test_batch`, `batches.meta`) và chỉ đường dẫn dưới đây. Dataset phải nguyên vẹn theo checksum torchvision.
"""), code("""CIFAR_BATCH_DIR = None  # ví dụ: '/kaggle/input/cifar10/cifar-10-batches-py'
if CIFAR_BATCH_DIR:
    src = Path(CIFAR_BATCH_DIR)
    if not all((src / name).is_file() for name in ['data_batch_1', 'data_batch_2', 'data_batch_3', 'data_batch_4', 'data_batch_5', 'test_batch', 'batches.meta']):
        raise FileNotFoundError('CIFAR_BATCH_DIR phải chứa đủ các file CIFAR-10 Python batches')
    dest = DATA / 'CIFAR10' / 'cifar-10-batches-py'
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dest, dirs_exist_ok=True)

from torchvision.datasets import CIFAR10
CIFAR10(str(DATA / 'CIFAR10'), train=True, download=True)
CIFAR10(str(DATA / 'CIFAR10'), train=False, download=True)
print('Dữ liệu sẵn sàng:', DATA)
"""), code("""# Khôi phục output đã lưu từ phiên trước; không ghi đè các file đang có.
RESULTS.mkdir(parents=True, exist_ok=True)
if RESTORE_FROM:
    source = Path(RESTORE_FROM)
    if not source.is_dir():
        raise FileNotFoundError(source)
    for run_dir in source.iterdir():
        if run_dir.is_dir():
            destination = RESULTS / run_dir.name
            if destination.exists():
                raise FileExistsError(f'Đã có {destination}; kiểm tra trước khi khôi phục')
            shutil.copytree(run_dir, destination)
    print('Đã khôi phục từ', source)
"""), md("""## Chạy thí nghiệm

Chạy lại cell sẽ resume run có checkpoint; run đã đủ budget được bỏ qua sau khi kiểm tra cấu hình. Thay `SEEDS` hoặc `METHODS` ở cell cấu hình nếu muốn chia nhỏ công việc. Thay đổi tham số thí nghiệm cần thư mục kết quả mới. Nếu phiên bị ngắt, lưu output Kaggle trước khi phiên kết thúc để chuyển sang phiên tiếp theo.
"""), code("""settings = {
    'entropy_top2500_gradient': (2500, 'gradient'),
    'gradient_fullpool': (50000, 'gradient'),
    'entropy_top2500_random': (2500, 'random'),
}
unknown = set(METHODS) - settings.keys()
if unknown:
    raise ValueError(f'Phương pháp không hợp lệ: {unknown}')

for method in METHODS:
    top_k, sampling = settings[method]
    for seed in SEEDS:
        out = RESULTS / f'cifar10_{method}_seed{seed}'
        checkpoint, config, metrics = out / 'checkpoint.pt', out / 'config.json', out / 'metrics.csv'
        expected = {'data': 'CIFAR10', 'model': 'resnet', 'seed': seed, 'nStart': 500,
                    'nQuery': 500, 'nEnd': 5000, 'trunc': -1, 'aug': 1,
                    'prior': 'entropy-topk', 'top_k': top_k, 'sampling': sampling,
                    'lr': 0.001, 'dropout': 0.5, 'max_epochs': 50, 'nEmb': 128,
                    'workers': 0, 'rounds': 0}
        if checkpoint.exists():
            if not config.exists():
                raise RuntimeError(f'Thiếu config để kiểm tra {out}')
            old = json.loads(config.read_text(encoding='utf-8'))
            mismatches = {k: (old.get(k), v) for k, v in expected.items() if old.get(k) != v}
            if mismatches:
                raise ValueError(f'Cấu hình không khớp ở {out}: {mismatches}')
            # Resume cả run hoàn thành để validate checkpoint và fingerprint dữ liệu.
        elif out.exists() and any(out.iterdir()):
            raise RuntimeError(f'Thư mục có dữ liệu nhưng không có checkpoint: {out}')

        cmd = [sys.executable, '-u', str(PROJECT / 'run.py'),
               '--data', 'CIFAR10', '--model', 'resnet', '--path', str(DATA),
               '--nStart', '500', '--nQuery', '500', '--nEnd', '5000',
               '--trunc', '-1', '--aug', '1', '--lr', '0.001', '--dropout', '0.5',
               '--max-epochs', '50', '--nEmb', '128', '--workers', '0',
               '--device', 'cuda', '--prior', 'entropy-topk', '--top-k', str(top_k),
               '--sampling', sampling, '--seed', str(seed), '--output', str(out)]
        if checkpoint.exists():
            cmd += ['--resume', str(checkpoint)]
        print('\\n>>>', method, 'seed', seed, flush=True)
        started = time.monotonic()
        subprocess.run(cmd, cwd=PROJECT, check=True)
        print(f'Kết thúc sau {(time.monotonic()-started)/60:.1f} phút', flush=True)
"""), md("""## Kiểm tra kết quả

Bảng hiển thị từng run có log, kể cả run chưa hoàn tất. Plot chỉ so sánh công bằng khi các run đều hoàn thành; notebook không trộn các seed/budget thiếu vào thống kê cuối.
"""), code("""import pandas as pd
records = []
for method in settings:
    for seed in range(5):
        f = RESULTS / f'cifar10_{method}_seed{seed}' / 'metrics.csv'
        if f.exists():
            df = pd.read_csv(f)
            if not df.empty:
                last = df.iloc[-1]
                records.append({'method': method, 'seed': seed, 'labels': int(last['labeled']),
                                'accuracy_pct': float(last['accuracy'])*100,
                                'logged_minutes': df[['train_seconds', 'acquisition_seconds', 'evaluate_seconds']].fillna(0).to_numpy().sum()/60})
summary = pd.DataFrame(records)
display(summary if not summary.empty else pd.DataFrame(columns=['method', 'seed', 'labels', 'accuracy_pct', 'logged_minutes']))
if not summary.empty:
    display(summary[summary.labels == 5000].groupby('method').agg(
        completed_seeds=('seed', 'count'), mean_accuracy=('accuracy_pct', 'mean'),
        std_accuracy=('accuracy_pct', 'std'), mean_logged_minutes=('logged_minutes', 'mean')))
"""), code("""# Chỉ vẽ khi đã hoàn thành toàn bộ 15 run.
if len(summary) == 15 and (summary.labels == 5000).all():
    paths = [str(RESULTS / f'cifar10_{method}_seed{seed}') for method in settings for seed in range(5)]
    subprocess.run([sys.executable, str(PROJECT / 'plot.py'), '--results', *paths,
                    '--budget', '5000', '--output', str(RESULTS / 'cifar10_ablation.png')],
                   cwd=PROJECT, check=True)
    from IPython.display import Image, display
    display(Image(filename=str(RESULTS / 'cifar10_ablation.png')))
else:
    print('Chưa đủ 15 run hoàn thành; chưa vẽ biểu đồ tổng hợp.')
""")]

notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.10"}}, "nbformat": 4, "nbformat_minor": 5}
target = Path(__file__).resolve().parents[1] / 'notebooks' / 'kaggle_cifar10_ablation.ipynb'
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
print(target)
