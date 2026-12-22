"""Fixed random Fourier features and cumulative labeled-set MMD."""
import math

import numpy as np
import torch


def fourier_features(values, seed, dimension=256, bandwidth=1.0, normalize=False):
    if dimension < 2 or not math.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError('Invalid MMD feature configuration')
    values = torch.as_tensor(values, dtype=torch.float32).reshape(len(values), -1)
    if not torch.isfinite(values).all():
        raise FloatingPointError('Non-finite MMD input features')
    if normalize:
        values = torch.nn.functional.normalize(values, p=2, dim=1)
    generator = torch.Generator().manual_seed(seed + 0x4D4D44)
    weights = torch.randn(values.shape[1], dimension, generator=generator) / bandwidth
    phases = torch.rand(dimension, generator=generator) * (2 * math.pi)
    features = torch.empty(len(values), dimension)
    for start in range(0, len(values), 512):
        features[start:start + 512] = (values[start:start + 512] @ weights + phases).cos()
    features *= math.sqrt(2.0 / dimension)
    return features


def pool_features(X, seed, dimension=256, bandwidth=7.0):
    values = torch.as_tensor(np.asarray(X), dtype=torch.float32).reshape(len(X), -1)
    if values.max() > 1:
        values = values / 255.0
    return fourier_features(values, seed, dimension, bandwidth)


def mmd_squared(features, selected):
    selected = np.asarray(selected, dtype=bool)
    if len(selected) != len(features) or not selected.any():
        raise ValueError('MMD needs a nonempty selected mask over the pool')
    difference = features[selected].double().mean(0) - features.double().mean(0)
    return float(difference.square().sum())


def greedy_mmd(features, labeled, n):
    labeled = np.asarray(labeled, dtype=bool)
    if n < 0 or n > int((~labeled).sum()):
        raise ValueError('Invalid MMD acquisition size')
    features64 = features.double()
    target = features64.mean(0)
    selected_sum = features64[labeled].sum(0)
    count = int(labeled.sum())
    available = ~labeled.copy()
    chosen = []
    for _ in range(n):
        candidate_mean = (selected_sum + features64) / (count + 1)
        scores = (candidate_mean - target).square().sum(1)
        scores[~torch.as_tensor(available)] = torch.inf
        index = int(scores.argmin())
        chosen.append(index)
        available[index] = False
        selected_sum += features64[index]
        count += 1
    return np.asarray(chosen, dtype=np.int64)
