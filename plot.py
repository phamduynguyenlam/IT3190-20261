"""Plot saved learning curves, including historical baseline results."""
import argparse
import json
from pathlib import Path
import re
import csv
from collections import defaultdict
import numpy as np


# Stable names and colors shared by MNIST and CIFAR-10 experiments.
MNIST_STYLES = {
    'mnist_entropy_top500_gradient': ('EAGLE', '#1f77b4'),
    'mnist_gradient_fullpool': ('Full-pool gradient', '#ff7f0e'),
    'mnist_entropy_top500_random': ('Entropy + random', '#2ca02c'),
    'mnist_mlp_rand': ('Random', '#ff7f0e'),
    'mnist_mlp_entropy': ('Entropy', '#2ca02c'),
    'mnist_mlp_coreset': ('CoreSet', '#d62728'),
    'mnist_mlp_bald': ('BALD', '#9467bd'),
}
CIFAR_STYLES = {
    'cifar10_entropy_top2500_gradient': ('EAGLE', '#1f77b4'),
    'cifar10_gradient_fullpool': ('Full-pool gradient', '#ff7f0e'),
    'cifar10_entropy_top2500_random': ('Entropy + random', '#2ca02c'),
    **{f'cifar10_resnet_{alg}': MNIST_STYLES[f'mnist_mlp_{alg}']
       for alg in ('rand', 'entropy', 'coreset', 'bald')},
}


def load_runs(roots, budget=None):
    records = []
    seen = set()
    for root in roots:
        root = Path(root)
        files = [root / 'metrics.csv'] if (root / 'metrics.csv').exists() else root.rglob('metrics.csv')
        for path in files:
            if path.resolve() in seen:
                continue
            seen.add(path.resolve())
            config_path = path.parent / 'config.json'
            if not config_path.exists():
                continue
            config = json.loads(config_path.read_text(encoding='utf-8'))
            with path.open(newline='', encoding='utf-8') as stream:
                for row in csv.DictReader(stream):
                    count, accuracy = int(row['labeled']), float(row['accuracy'])
                    if budget is not None and count > budget:
                        continue
                    if np.isfinite(accuracy):
                        records.append(dict(labeled=count, accuracy=accuracy, seed=config['seed'],
                            data=config['data'], run=re.sub(r'_seed[0-9]+$', '', path.parent.name)))
    if not records:
        raise ValueError('No matching metrics.csv/config.json found')
    if len({row['data'] for row in records}) != 1:
        raise ValueError('Plot one dataset at a time')
    return records


def plot_runs(roots, budget, output, ymax=None):
    frame = load_runs(roots, budget)
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(figsize=(9, 5))
    groups = defaultdict(lambda: defaultdict(list))
    for row in frame:
        groups[row['run']][row['labeled']].append(row['accuracy'] * 100)
    for label, counts in sorted(groups.items()):
        x = sorted(counts)
        mean = np.array([np.mean(counts[n]) for n in x])
        styles = MNIST_STYLES if str(frame[0]['data']).lower() == 'mnist' else CIFAR_STYLES
        style = styles.get(label.lower())
        if style:
            axes.plot(x, mean, label=style[0], color=style[1])
        else:
            axes.plot(x, mean, label=label)
    axes.set(xlabel='Total acquired labels', ylabel='Test accuracy (%)')
    dataset = str(frame[0]['data']).lower()
    if dataset == 'mnist':
        axes.set_ylim(80, 95)
    elif dataset == 'cifar10':
        axes.set_ylim(top=71)
    if ymax is not None:
        axes.set_ylim(top=ymax)
    axes.legend(fontsize='small')
    axes.grid(alpha=0.2)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    overwriting = output.exists()
    figure.savefig(output)
    plt.close(figure)
    print(f'{"Overwrote" if overwriting else "Saved"}: {output}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--results', nargs='+', type=Path)
    group.add_argument('--mnist-slides', action='store_true',
                       help='write slides/mnist_ablation.pdf and slides/mnist_baselines.pdf for seeds 0–4')
    parser.add_argument('--budget', type=int, help='plot only label counts up to this budget')
    parser.add_argument('--output', type=Path, help='output image path; existing files are overwritten')
    parser.add_argument('--ymax', type=float,
                        help='override upper accuracy limit in percent (CIFAR-10 defaults to 71)')
    opts = parser.parse_args(argv)
    if opts.budget is not None and opts.budget < 1:
        parser.error('budget must be positive')
    if opts.ymax is not None and (not np.isfinite(opts.ymax) or not 0 < opts.ymax <= 100):
        parser.error('ymax must be finite and between 0 and 100')
    if not opts.mnist_slides:
        plot_runs(opts.results, opts.budget, opts.output or Path('results/learning_curve.png'), opts.ymax)
        return
    if opts.output is not None or opts.budget is not None or opts.ymax is not None:
        parser.error('--mnist-slides uses fixed output paths and budget 1000')
    root = Path(__file__).resolve().parent
    main_runs = [root / 'results' / f'mnist_entropy_top500_gradient_seed{s}' for s in range(5)]
    ablations = [root / 'results' / f'{name}_seed{s}' for name in
                 ('mnist_gradient_fullpool', 'mnist_entropy_top500_random') for s in range(5)]
    baselines = [root / 'results' / ('mnist_baselines_b20_budget1000' if s < 4
                 else 'mnist_baselines_b20_budget1000_seeds456') /
                 f'MNIST_mlp_{alg}_seed{s}' for alg in ('rand', 'entropy', 'coreset', 'bald')
                 for s in range(5)]
    for directory in main_runs + ablations + baselines:
        if not (directory / 'config.json').is_file() or not (directory / 'metrics.csv').is_file():
            raise FileNotFoundError(f'Missing config.json or metrics.csv: {directory}')
        with (directory / 'metrics.csv').open(newline='', encoding='utf-8') as stream:
            rows = list(csv.DictReader(stream))
        if not rows or int(rows[-1]['labeled']) != 1000:
            raise ValueError(f'Run has not completed budget 1000: {directory}')
    plot_runs(main_runs + ablations, 1000, root / 'slides' / 'mnist_ablation.pdf')
    plot_runs(main_runs + baselines, 1000, root / 'slides' / 'mnist_baselines.pdf')


if __name__ == '__main__':
    main()
