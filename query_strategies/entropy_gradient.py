"""Prior-filtered pseudo-gradient farthest-first acquisition."""
import time
import numpy as np
import torch
from .strategy import Strategy
from .priors import build_prior


def gradient_farthest_first(embeddings, probabilities, n):
    """Euclidean k-center heuristic on vec((p - one_hot(argmax p)) h^T).

    Factorized dot products avoid materializing N x C x d gradients. First
    center has largest gradient norm; all ties follow input (pool) order.
    """
    h, p = np.asarray(embeddings, dtype=np.float64), np.asarray(probabilities, dtype=np.float64)
    if (h.ndim != 2 or p.ndim != 2 or len(h) != len(p) or p.shape[1] < 2
            or not 0 <= n <= len(h) or not np.isfinite(h).all()
            or not np.isfinite(p).all() or (p < 0).any()
            or not np.allclose(p.sum(1), 1)):
        raise ValueError('Invalid gradient coverage inputs')
    residual = p.copy()
    residual[np.arange(len(p)), p.argmax(1)] -= 1
    norms = (h * h).sum(1) * (residual * residual).sum(1)
    available = np.ones(len(h), dtype=bool)
    nearest = np.full(len(h), np.inf)
    selected = []
    for step in range(n):
        offsets = np.flatnonzero(available)
        score = norms if step == 0 else nearest
        index = offsets[np.argmax(score[offsets])]
        selected.append(index)
        available[index] = False
        squared_distance = norms + norms[index] - 2 * (h @ h[index]) * (residual @ residual[index])
        nearest = np.minimum(nearest, np.maximum(squared_distance, 0))
    return np.asarray(selected, dtype=np.int64)


class EagleSampling(Strategy):
    VERSION = 'entropy-gradient-farthest-first-v2'

    def __init__(self, *args):
        super().__init__(*args)
        self.prior = build_prior(self.args['prior'], self.args['top_k'])

    @torch.no_grad()
    def query(self, n):
        indices = np.flatnonzero(~self.idxs_lb)
        if not 1 <= n <= len(indices):
            raise ValueError('Invalid query size')
        started = time.perf_counter()
        embeddings, probabilities = self.get_embedding(
            self.X[indices], torch.zeros(len(indices), dtype=torch.long), return_probs=True)
        entropy = -torch.special.xlogy(probabilities, probabilities).sum(1)
        if not torch.isfinite(entropy).all():
            raise FloatingPointError('Invalid predictive entropy')
        feature_seconds = time.perf_counter() - started
        started = time.perf_counter()
        shortlist = self.prior.candidates(probabilities.numpy(), n)
        sampling = self.args.get('sampling', 'gradient')
        if sampling == 'random':
            chosen = np.random.choice(len(shortlist), size=n, replace=False)
        else:
            chosen = gradient_farthest_first(embeddings[shortlist].numpy(), probabilities[shortlist].numpy(), n)
        offsets = shortlist[chosen]
        self.last_query_details = dict(prior=self.args['prior'], sampling=sampling, candidate_pool_size=len(shortlist),
            feature_seconds=feature_seconds, selection_seconds=time.perf_counter() - started,
            selected_entropy_mean=float(entropy[offsets].mean()), uses_hidden_pool_labels=False)
        return indices[offsets]


# Historical import name for notebooks and scripts saved before the EAGLE rename.
EntropyGradientSampling = EagleSampling
