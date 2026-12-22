"""EAGLE: entropy-filtered pseudo-gradient farthest-first acquisition."""
import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import time

# Conda MKL and PyTorch can ship separate Intel OpenMP DLLs on Windows.
# Use MKL's sequential backend before NumPy/PyTorch initialize either runtime.
if os.name == 'nt':
    os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')

import numpy as np
import torch

from batch_diversity import batch_diversity_metrics
from dataset import get_dataset, get_handler
from experiment import (seed_everything, acquisition_rng, restore_rng, validate_query,
                        data_fingerprint, validate_resume, save_round)
from models import MLP, LinearModel
from query_strategies import EagleSampling
from query_strategies.priors import PRIOR_REGISTRY
from training_config import dataset_args
import resnet
import vgg

PIPELINE_VERSION = 'prior-gradient-v1'


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior', choices=tuple(PRIOR_REGISTRY), default='entropy-topk')
    parser.add_argument('--top-k', type=int, default=500)
    parser.add_argument('--sampling', choices=['gradient', 'random'], default='gradient',
                        help='gradient farthest-first, or uniform shortlist sampling for ablation')
    parser.add_argument('--data', choices=['MNIST', 'FashionMNIST', 'CIFAR10', 'SVHN'], default='MNIST')
    parser.add_argument('--model', choices=['mlp', 'lin', 'resnet', 'vgg'], default='mlp')
    parser.add_argument('--path', default='data')
    parser.add_argument('--nStart', type=int)
    parser.add_argument('--nQuery', type=int)
    parser.add_argument('--nEnd', type=int)
    parser.add_argument('--nEmb', type=int, default=128)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--max-epochs', type=int, default=50)
    parser.add_argument('--aug', type=int, choices=[0, 1], default=0)
    parser.add_argument('--trunc', type=int, default=10000, help='pool size; -1 uses all training data')
    parser.add_argument('--rounds', type=int, default=0, help='acquisitions after initial training; 0 uses budget')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--resume', type=Path, help='trusted checkpoint.pt from this pipeline')
    opts = parser.parse_args(argv)
    defaults = (500, 500, 5000) if opts.data in ('CIFAR10', 'SVHN') else (100, 20, 1000)
    for key, value in zip(('nStart', 'nQuery', 'nEnd'), defaults):
        if getattr(opts, key) is None:
            setattr(opts, key, value)
    if (min(opts.nStart, opts.nQuery, opts.nEmb, opts.max_epochs, opts.top_k) < 1
            or opts.nEnd < opts.nStart or opts.rounds < 0 or opts.workers < 0
            or (opts.trunc != -1 and opts.trunc < 1) or not 0 <= opts.dropout < 1
            or not math.isfinite(opts.lr) or opts.lr <= 0 or not 0 <= opts.seed < 2**32):
        parser.error('Invalid budget, training or prior configuration')
    if opts.model in ('resnet', 'vgg') and opts.data not in ('CIFAR10', 'SVHN'):
        parser.error('ResNet/VGG require CIFAR10 or SVHN')
    if opts.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA requested but unavailable')
    return opts


def main(argv=None):
    opts = parse_args(argv)
    seed_everything(opts.seed)
    X, Y, X_test, Y_test = get_dataset(opts.data, opts.path)
    if opts.trunc != -1:
        order = np.random.permutation(len(Y))[:opts.trunc]
        X, Y = X[order], Y[order]
    X, X_test = np.asarray(X), np.asarray(X_test)
    Y, Y_test = torch.as_tensor(Y).long(), torch.as_tensor(Y_test).long()
    if opts.nStart > len(Y):
        raise ValueError('Initial labeled set exceeds training pool')
    budget = min(opts.nEnd, len(Y))
    final_round = math.ceil((budget - opts.nStart) / opts.nQuery)
    if opts.rounds:
        final_round = min(final_round, opts.rounds)
    labeled = np.zeros(len(Y), dtype=bool)
    initial = np.arange(len(Y))
    np.random.default_rng(opts.seed).shuffle(initial)
    labeled[initial[:opts.nStart]] = True
    dim = X.shape[1:]
    if opts.model == 'mlp':
        net = MLP(dim, emb_size=opts.nEmb, num_classes=10, dropout=opts.dropout)
    elif opts.model == 'lin':
        net = LinearModel(dim, num_classes=10, dropout=opts.dropout)
    elif opts.model == 'resnet':
        net = resnet.ResNet(resnet.BasicBlock, [2, 2, 2, 2], num_classes=10, dropout=opts.dropout)
    else:
        net = vgg.VGG('VGG16', num_classes=10, dropout=opts.dropout)
    args = dataset_args(opts.data, opts.aug, opts.workers)
    args.update(lr=opts.lr, max_epochs=opts.max_epochs, device=opts.device, n_classes=10,
                prior=opts.prior, top_k=opts.top_k, sampling=opts.sampling)
    strategy = EagleSampling(X, Y, labeled, net, get_handler(opts.data), args)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(opts).items()}
    config.update(alg='EAGLE', pipeline_version=PIPELINE_VERSION,
                  rng_protocol='isolated-acquisition-v1')
    output = opts.output or (opts.resume.parent if opts.resume else
                            Path('results') / f'{opts.data}_{opts.model}_{opts.sampling}_seed{opts.seed}')
    fingerprint = data_fingerprint(X, Y, X_test, Y_test)
    history, selections, acquisition_history = [], [np.flatnonzero(labeled).tolist()], []
    start_round = 0
    if opts.resume:
        saved = torch.load(opts.resume, map_location='cpu', weights_only=False)
        validate_resume(saved, config, fingerprint)
        history, selections = saved['history'], saved['selections']
        acquisition_history = saved['acquisition_history']
        labeled = saved['labeled']
        if int(labeled.sum()) > budget or final_round < history[-1]['round']:
            raise ValueError('Resume budget/round limit is below completed experiment')
        strategy.update(labeled)
        strategy.clf = deepcopy(net).to(strategy.device)
        strategy.clf.load_state_dict(saved['model'])
        start_round = history[-1]['round'] + 1
        restore_rng(saved['rng'])
    elif (output / 'checkpoint.pt').exists():
        raise ValueError('Output already has a checkpoint; use --resume or a new --output')
    output.mkdir(parents=True, exist_ok=True)
    (output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    np.savez(output / 'initial_pool.npz', initial_indices=np.asarray(selections[0]),
             fingerprint=fingerprint, seed=opts.seed)

    def sync_device():
        if strategy.device.type == 'cuda':
            torch.cuda.synchronize(strategy.device)

    for rd in range(start_round, final_round + 1):
        acquisition_seconds = 0.0
        diversity, details = {}, None
        if rd:
            sync_device()
            started = time.perf_counter()
            n = min(opts.nQuery, budget - int(labeled.sum()), int((~labeled).sum()))
            with acquisition_rng(opts.seed, rd):
                selected = validate_query(strategy.query(n), n, labeled)
            labeled[selected] = True
            selections.append(selected.tolist())
            strategy.update(labeled)
            sync_device()
            acquisition_seconds = time.perf_counter() - started
            details = dict(strategy.last_query_details)
            details.update(round=rd, selected_indices=selected.tolist())
            with acquisition_rng(opts.seed, rd * 16 + 12):
                embeddings = strategy.get_embedding(X[selected], torch.zeros(n, dtype=torch.long))
                diversity = batch_diversity_metrics(embeddings)
        sync_device()
        started = time.perf_counter()
        strategy.train()
        sync_device()
        train_seconds = time.perf_counter() - started
        started = time.perf_counter()
        predictions = strategy.predict(X_test, Y_test)
        sync_device()
        evaluate_seconds = time.perf_counter() - started
        accuracy = float((predictions == Y_test).float().mean())
        count = int(labeled.sum())
        row = dict(round=rd, labeled=count, labels_train=count, labels_total=count, accuracy=accuracy,
                   acquisition_seconds=acquisition_seconds, train_seconds=train_seconds,
                   evaluate_seconds=evaluate_seconds, epochs=strategy.epochs_trained,
                   seed=opts.seed, alg='EAGLE', **diversity)
        if details is not None:
            row.update({k: v for k, v in details.items() if k not in ('round', 'selected_indices')})
            details.update(diversity)
            acquisition_history.append(details)
        history.append(row)
        save_round(output, strategy, config, fingerprint, history, selections, acquisition_history)
        print(f'{count} labels: test accuracy {accuracy:.6f}', flush=True)
    print(f'Results: {output / "metrics.csv"}', flush=True)


if __name__ == '__main__':
    main()
