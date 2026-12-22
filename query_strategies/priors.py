"""Candidate-filter interface; register another prior here to extend acquisition."""
import numpy as np
import torch

class EntropyTopKPrior:
    def __init__(self, top_k):
        if top_k < 1:
            raise ValueError('top_k must be positive')
        self.top_k = top_k

    def candidates(self, probabilities, n):
        if (probabilities.ndim != 2 or not 1 <= n <= len(probabilities)
                or not np.isfinite(probabilities).all() or (probabilities < 0).any()
                or not np.allclose(probabilities.sum(1), 1)):
            raise ValueError('Invalid probabilities or query size')
        values = torch.as_tensor(probabilities)
        entropy = -torch.special.xlogy(values, values).sum(1).numpy()
        # Ascending offsets ensure distance ties follow global pool index.
        return np.sort(np.argsort(-entropy, kind='stable')[:max(n, self.top_k)])

PRIOR_REGISTRY = {'entropy-topk': EntropyTopKPrior}

def build_prior(name, top_k):
    try:
        factory = PRIOR_REGISTRY[name]
    except KeyError as error:
        raise ValueError(f'Unknown prior: {name}') from error
    return factory(top_k=top_k)
