"""Greedy MMD reduction for the cumulative labeled set."""
import time
from copy import deepcopy

import torch

from distribution_fit import fourier_features, greedy_mmd
from .strategy import Strategy


class MMDHerding(Strategy):
    def __init__(self, X, Y, idxs_lb, net, handler, args):
        super().__init__(X, Y, idxs_lb, net, handler, args)
        self.mmd_features = args['mmd_features']
        self.feature_source = args.get('mmd_feature_source', 'pixel')
        self.fixed_feature_model = None
        self.feature_seconds = 0.0
        self.selection_seconds = 0.0

    def _embedding_features(self):
        if self.feature_source == 'fixed':
            if self.fixed_feature_model is None:
                self.fixed_feature_model = deepcopy(self.clf).to(self.device).eval()
                for parameter in self.fixed_feature_model.parameters():
                    parameter.requires_grad_(False)
            current_model = self.clf
            try:
                self.clf = self.fixed_feature_model
                embeddings = self.get_embedding(self.X, torch.zeros(self.n_pool, dtype=torch.long))
            finally:
                self.clf = current_model
        else:
            embeddings = self.get_embedding(self.X, torch.zeros(self.n_pool, dtype=torch.long))
        return fourier_features(embeddings, self.args['seed'], self.args['mmd_dim'],
                                self.args['mmd_embedding_bandwidth'],
                                normalize=self.args['mmd_l2_normalize'])

    def query(self, n):
        started = time.perf_counter()
        if self.feature_source != 'pixel':
            self.mmd_features = self._embedding_features()
        self.feature_seconds = time.perf_counter() - started
        started = time.perf_counter()
        selected = greedy_mmd(self.mmd_features, self.idxs_lb, n)
        self.selection_seconds = time.perf_counter() - started
        return selected

    def state_dict(self):
        return {'version': 'mmd-herding-embedding-v1',
                'feature_source': self.feature_source,
                'fixed_feature_model': (None if self.fixed_feature_model is None else
                    {key: value.detach().cpu().clone() for key, value in
                     self.fixed_feature_model.state_dict().items()})}

    def load_state_dict(self, state):
        if (state.get('version') != 'mmd-herding-embedding-v1' or
                state.get('feature_source') != self.feature_source):
            raise ValueError('Incompatible MMD Herding checkpoint')
        if self.feature_source == 'fixed':
            if state.get('fixed_feature_model') is None:
                return
            self.fixed_feature_model = deepcopy(self.net).to(self.device).eval()
            self.fixed_feature_model.load_state_dict(state['fixed_feature_model'])
            for parameter in self.fixed_feature_model.parameters():
                parameter.requires_grad_(False)
