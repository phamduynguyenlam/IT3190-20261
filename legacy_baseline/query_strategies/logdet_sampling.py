"""Sequential experimental design on normalized task embeddings."""
import math
import time
from copy import deepcopy

import numpy as np
import torch
from torch.nn import functional as F

from .strategy import Strategy


def design_inverse(embeddings, labeled, regularization):
    h = F.normalize(embeddings.double(), dim=1)
    matrix = regularization * torch.eye(h.shape[1], dtype=torch.float64)
    matrix += h[labeled].T @ h[labeled]
    factor = torch.linalg.cholesky(matrix)
    return h, torch.cholesky_inverse(factor)


def update_design_inverse(inverse, point):
    direction = inverse @ point
    denominator = 1 + point @ direction
    updated = inverse - torch.outer(direction, direction) / denominator
    return (updated + updated.T) / 2


class LogDetSampling(Strategy):
    VERSION = 'logdet-task-embedding-v1'

    @torch.no_grad()
    def query(self, n, oracle=None):
        head_lr = self.args.get('logdet_head_lr', 0.0)
        if (oracle is not None) != (head_lr > 0):
            raise ValueError('LogDet oracle must match positive head learning rate')
        indices = np.flatnonzero(~self.idxs_lb)
        if not 1 <= n <= len(indices):
            raise ValueError('Invalid LogDet query size')
        started = time.perf_counter()
        embeddings, probabilities = self.get_embedding(
            self.X, torch.zeros(self.n_pool, dtype=torch.long), return_probs=True)
        if not torch.isfinite(embeddings).all() or not torch.isfinite(probabilities).all():
            raise FloatingPointError('Non-finite LogDet pool outputs')
        h, inverse = design_inverse(embeddings, self.idxs_lb,
                                   self.args.get('logdet_lambda', 1.0))
        candidates = h[indices]
        leverage = ((candidates @ inverse) * candidates).sum(1)
        feature_seconds = time.perf_counter() - started
        started = time.perf_counter()
        raw = embeddings[indices].double()
        p = probabilities[indices].double()
        head = None
        if head_lr > 0:
            original = (getattr(self.clf, 'linear', None) or
                        getattr(self.clf, 'classifier', None) or getattr(self.clf, 'lm', None))
            if not isinstance(original, torch.nn.Linear):
                raise ValueError('LogDet head adaptation requires a linear head')
            head = deepcopy(original).cpu().double().eval()
        available = torch.ones(len(indices), dtype=torch.bool)
        selected, gains, entropies, sampled_probabilities = [], [], [], []
        head_update_seconds = 0.0
        for _ in range(n):
            if head is not None:
                p = head(raw).softmax(1)
            entropy = -torch.special.xlogy(p, p).sum(1) / math.log(self.n_classes)
            weight = entropy if self.args.get('logdet_uncertainty', 'entropy') == 'entropy' else torch.ones_like(entropy)
            gain = torch.log1p(weight * leverage.clamp_min(0))
            log_weight = self.args.get('logdet_beta', 1.0) * gain
            if self.args.get('logdet_prior', 'uniform') == 'entropy':
                log_weight += entropy.log()
            log_weight[~available] = -torch.inf
            if not torch.isfinite(log_weight[available]).any():
                # An exactly zero entropy prior has no mass; use uniform base.
                log_weight = self.args.get('logdet_beta', 1.0) * gain
                log_weight[~available] = -torch.inf
            distribution = log_weight.softmax(0)
            if not torch.isfinite(distribution).all():
                raise FloatingPointError('Non-finite LogDet sampling distribution')
            chosen = int(torch.multinomial(distribution, 1))
            selected.append(int(indices[chosen]))
            gains.append(float(gain[chosen]))
            entropies.append(float(entropy[chosen]))
            sampled_probabilities.append(float(distribution[chosen]))
            point = candidates[chosen]
            direction = inverse @ point
            denominator = 1 + point @ direction
            leverage -= (candidates @ direction).square() / denominator
            inverse = update_design_inverse(inverse, point)
            available[chosen] = False
            if head is not None:
                update_started = time.perf_counter()
                label = int(oracle(selected[-1]))
                if not 0 <= label < self.n_classes:
                    raise ValueError('Oracle label outside class range')
                residual = p[chosen].clone()
                residual[label] -= 1
                head.weight -= head_lr * residual[:, None] * raw[chosen][None, :]
                if head.bias is not None:
                    head.bias -= head_lr * residual
                head_update_seconds += time.perf_counter() - update_started
        self.last_query_details = dict(
            algorithm_version=self.VERSION, selected_indices=selected,
            selected_gains=gains, selected_entropy=entropies,
            selected_probabilities=sampled_probabilities,
            gain_mean=float(np.mean(gains)), embedding_seconds=feature_seconds,
            selection_seconds=time.perf_counter() - started,
            head_update_seconds=head_update_seconds,
            oracle_per_query=head is not None)
        return np.asarray(selected, dtype=np.int64)
