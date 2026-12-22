import math
import time
from collections import deque

import numpy as np
import torch
from scipy.stats import kendalltau, spearmanr
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .conditional_improvement import ConditionalImprovementStrategy


def ranking_metrics(scores, losses, k):
    def comparable_pairs(values):
        counts = np.unique(values, return_counts=True)[1]
        return len(values) * (len(values) - 1) // 2 - int((counts * (counts - 1)).sum()) // 2

    loss_pairs = comparable_pairs(losses)
    score_pairs = comparable_pairs(scores)
    tau = spearman = accuracy = None
    if loss_pairs and score_pairs:
        tau = float(kendalltau(scores, losses).statistic)
        spearman = float(spearmanr(scores, losses).statistic)
        # Tau-b gives (concordant - discordant) after adjusting for ties.
        accuracy = float(np.clip(0.5 + 0.5 * tau * math.sqrt(score_pairs / loss_pairs), 0, 1))
    elif loss_pairs:
        accuracy = 0.5
    predicted = np.argsort(-scores, kind='stable')[:k]
    oracle = np.argsort(-losses, kind='stable')[:k]
    return {'pairwise_accuracy': accuracy, 'spearman': spearman, 'kendall_tau': tau,
            'precision_at_k': len(np.intersect1d(predicted, oracle)) / k,
            'mean_utility_at_k': float(losses[predicted].mean())}


class PointLossRanking(ConditionalImprovementStrategy):
    """Learn rankings from true CE observed after selection, grouped by task snapshot."""

    def __init__(self, *args):
        super().__init__(*args)
        self.history = self.args.get('ocil_point_loss_history', 0)
        self.sampling = self.args.get('ocil_point_loss_sampling', 'percentile')
        self.snapshots = deque(maxlen=self.history)
        self.debug_snapshot = None
        self.version += '-point-loss-v1'
        self.replay.version += '-point-loss-v1'

    @torch.no_grad()
    def query(self, n):
        indices = np.flatnonzero(~self.idxs_lb)
        started = time.perf_counter()
        dataset = self.handler(self.X[indices], torch.zeros(len(indices), dtype=torch.long),
                               transform=self.args['transformTest'])
        loader = DataLoader(dataset, shuffle=False, **self.args['loader_te_args'])
        logits = torch.empty(len(indices), self.n_classes)
        embeddings = torch.empty(len(indices), self.net.get_embedding_dim())
        self.clf.eval()
        for inputs, _, positions in loader:
            outputs, hidden = self.clf(inputs.to(self.device))
            logits[positions] = outputs.cpu()
            embeddings[positions] = hidden.cpu()
        self.embedding_seconds = time.perf_counter() - started

        started = time.perf_counter()
        probabilities = logits.softmax(1)
        entropy = -torch.special.xlogy(probabilities, probabilities).sum(1)
        if self.feature_source == 'task-embedding':
            features = torch.cat((embeddings, probabilities), dim=1)
        else:
            top = probabilities.topk(2, dim=1).values
            residual = probabilities - F.one_hot(probabilities.argmax(1), self.n_classes)
            norm = embeddings.norm(dim=1)
            statistics = torch.stack((entropy / math.log(self.n_classes), top[:, 0],
                                      top[:, 0] - top[:, 1], residual.norm(dim=1) * norm, norm), dim=1)
            features = torch.cat((probabilities, statistics), dim=1)
        scores = self.improvement_classifier(features.to(self.device)).cpu()
        if not all(torch.isfinite(values).all() for values in (logits, features, scores)):
            raise FloatingPointError('Non-finite point-loss ranking scores or inputs')
        guided = self.completed_rounds >= self.warmup_rounds and self.update_count > 0
        exploitation_count = exploration_count = None
        candidate_pool_size = None
        if self.sampling in ('shortlist-ranking', 'shortlist-random'):
            shortlist = np.argsort(-entropy.numpy(), kind='stable')[:self.top_k]
            candidate_pool_size = len(shortlist)
            exploitation_count = math.floor(n * (1 - self.exploration))
            exploration_count = n - exploitation_count
            if guided and self.sampling == 'shortlist-ranking':
                ordered = np.argsort(-scores.numpy()[shortlist], kind='stable')
                top = shortlist[ordered[:exploitation_count]]
            else:
                top = np.random.choice(shortlist, size=exploitation_count, replace=False)
        elif self.sampling == 'topk-random':
            exploitation_count = math.floor(n * (1 - self.exploration)) if guided else 0
            exploration_count = n - exploitation_count
            # Candidates are ordered by pool index, which breaks tied scores deterministically.
            top = (np.argsort(-scores.numpy(), kind='stable')[:exploitation_count]
                   if exploitation_count else np.empty(0, dtype=np.int64))
        if exploitation_count is not None:
            available = np.ones(len(indices), dtype=bool)
            available[top] = False
            random_offsets = np.random.choice(np.flatnonzero(available), size=exploration_count, replace=False)
            offsets = np.concatenate((top, random_offsets))
        else:
            percentiles, _ = self._scores_from_outputs(scores)
            offsets, _ = self._select_with_prior(probabilities.numpy(), embeddings.numpy(), entropy.numpy(),
                                                 percentiles.numpy(), n, guided)
        self.selection_seconds = time.perf_counter() - started
        started = time.perf_counter()
        selected = indices[offsets]
        current = {'indices': indices, 'features': features, 'logits': logits,
                   'state_round': self.completed_rounds}
        if not self.history:
            rows = np.argsort(selected)
            offsets_sorted = offsets[rows]
            current = {'indices': selected[rows], 'features': features[offsets_sorted],
                       'logits': logits[offsets_sorted], 'state_round': self.completed_rounds}
        self.pending_snapshot = {'current': current, 'indices': selected, 'scores': scores[offsets],
                                 'candidate_pool_size': candidate_pool_size,
                                 'exploitation_count': exploitation_count, 'exploration_count': exploration_count,
                                 'cache_seconds': time.perf_counter() - started}
        if self.args.get('ocil_debug_pool', False):
            self.debug_snapshot = (indices, logits, scores, entropy, n)
        return selected

    def observe(self, queried_indices, true_labels, round_index=None):
        pending = self.pending_snapshot
        if (pending is None or len(np.unique(queried_indices)) != len(queried_indices)
                or not np.array_equal(queried_indices, pending['indices'])):
            raise ValueError('Observed batch does not match point-loss query')
        labels = torch.as_tensor(true_labels, dtype=torch.long)
        started = time.perf_counter()
        current = pending['current']
        for snapshot in (*self.snapshots, current):
            rows = np.searchsorted(snapshot['indices'], queried_indices)
            if np.any(rows >= len(snapshot['indices'])) or not np.array_equal(snapshot['indices'][rows], queried_indices):
                raise ValueError('Queried samples are missing from a point-loss snapshot')
            losses = F.cross_entropy(snapshot['logits'][rows], labels, reduction='none')
            self.replay.add(snapshot['features'][rows], losses, losses, snapshot['state_round'],
                            sample_indices=queried_indices)
        target_seconds = time.perf_counter() - started
        details = {f'pre_update_{key}': value for key, value in ranking_metrics(
            pending['scores'].numpy(), losses.numpy(), min(5, len(losses))).items()}
        started = time.perf_counter()
        training_loss = self.update_improvement_classifier()
        training_seconds = time.perf_counter() - started
        details.update(round=round_index, selected_indices=queried_indices.tolist(),
                       candidate_pool_size=pending['candidate_pool_size'],
                       exploitation_count=pending['exploitation_count'], exploration_count=pending['exploration_count'],
                       utility_mean=float(losses.mean()), point_loss_current_samples=len(labels),
                       point_loss_historical_samples=len(self.snapshots) * len(labels),
                       point_loss_new_samples=(len(self.snapshots) + 1) * len(labels),
                       replay_size=len(self.replay), replay_state_rounds=len({e['round'] for e in self.replay.entries}),
                       ranking_pair_count=self.ranking_training_pair_count, ranking_training_loss=training_loss,
                       point_loss_cache_seconds=pending['cache_seconds'], point_loss_target_seconds=target_seconds,
                       point_loss_training_seconds=training_seconds, ranking_top_k=min(5, len(losses)))
        self.snapshots.append(current)
        details['point_loss_cache_bytes'] = sum(
            snapshot['indices'].nbytes + sum(t.numel() * t.element_size() for t in
                                           (snapshot['features'], snapshot['logits']))
            for snapshot in self.snapshots)
        self.pending_snapshot = None
        self.completed_rounds += 1
        return details

    @torch.no_grad()
    def evaluate_debug_pool(self, labels):
        started = time.perf_counter()
        indices, logits, scores, entropy, n = self.debug_snapshot
        self.debug_snapshot = None
        losses = F.cross_entropy(logits, torch.as_tensor(labels, dtype=torch.long)[indices], reduction='none').numpy()
        result = {f'debug_pool_{key}': value for key, value in ranking_metrics(scores.numpy(), losses, n).items()}
        result.update(debug_pool_entropy_mean_loss_at_k=float(losses[np.argsort(-entropy.numpy(), kind='stable')[:n]].mean()),
                      debug_pool_oracle_mean_loss_at_k=float(np.sort(losses)[-n:].mean()),
                      debug_pool_size=len(indices), debug_pool_top_k=n,
                      debug_pool_seconds=time.perf_counter() - started)
        return result

    def state_dict(self):
        state = super().state_dict()
        state['point_loss_snapshots'] = list(self.snapshots)
        return state

    def load_state_dict(self, state):
        super().load_state_dict(state)
        snapshots = state['point_loss_snapshots']
        if len(snapshots) != min(self.history, self.completed_rounds):
            raise ValueError('Invalid point-loss snapshot history length')
        self.snapshots.extend(snapshots)
