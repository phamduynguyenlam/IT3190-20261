import unittest
import numpy as np
import torch
from distribution_fit import pool_features, fourier_features, mmd_squared, greedy_mmd
from query_strategies.mmd_herding import MMDHerding


class DistributionFitTests(unittest.TestCase):
    def test_greedy_matches_direct_mmd_and_never_requeries(self):
        features = torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
        labeled = np.array([True, False, False, False])
        chosen = greedy_mmd(features, labeled, 2)
        self.assertEqual(len(set(chosen)), 2)
        for index in chosen:
            candidates = [i for i in range(4) if not labeled[i]]
            expected = min(candidates, key=lambda i: mmd_squared(features, labeled | (np.arange(4) == i)))
            self.assertEqual(index, expected)
            labeled[index] = True

    def test_fixed_features_ignore_labels_and_global_rng(self):
        images = np.arange(4 * 4 * 4, dtype=np.uint8).reshape(4, 4, 4)
        torch.manual_seed(11)
        expected = torch.rand(1)
        torch.manual_seed(11)
        first = pool_features(images, 3, dimension=16)
        second = pool_features(images, 3, dimension=16)
        torch.testing.assert_close(first, second)
        torch.testing.assert_close(torch.rand(1), expected)

    def test_embedding_kernel_normalization_and_dynamic_rounds(self):
        embeddings = torch.tensor([[1., 0.], [0., 2.], [1., 1.], [-1., 0.]])
        normalized = torch.nn.functional.normalize(embeddings, dim=1)
        torch.testing.assert_close(
            fourier_features(embeddings, 5, 16, 0.8, normalize=True),
            fourier_features(normalized, 5, 16, 0.8))
        strategy = MMDHerding.__new__(MMDHerding)
        strategy.feature_source = 'task'
        strategy.idxs_lb = np.array([True, False, False, False])
        strategy.args = {'seed': 5, 'mmd_dim': 16, 'mmd_embedding_bandwidth': 0.8,
                         'mmd_l2_normalize': True}
        strategy.X = torch.zeros(4, 1)
        strategy.n_pool = 4
        strategy.clf = type('Model', (), {'scale': 1.0})()
        strategy.get_embedding = lambda x, y: embeddings * strategy.clf.scale
        first = strategy.query(1)
        first_features = strategy.mmd_features.clone()
        strategy.clf.scale = 2.0
        strategy.query(1)
        torch.testing.assert_close(strategy.mmd_features, first_features)
        strategy.args['mmd_l2_normalize'] = False
        strategy.query(1)
        self.assertFalse(torch.allclose(strategy.mmd_features, first_features))
        self.assertEqual(len(first), 1)

    def test_fixed_herding_encoder_survives_model_change_and_resume(self):
        embeddings = torch.tensor([[1., 0.], [0., 1.], [1., 1.], [-1., 0.]])
        def make_strategy():
            strategy = MMDHerding.__new__(MMDHerding)
            strategy.feature_source = 'fixed'
            strategy.idxs_lb = np.array([True, False, False, False])
            strategy.args = {'seed': 5, 'mmd_dim': 16, 'mmd_embedding_bandwidth': 0.8,
                             'mmd_l2_normalize': False}
            strategy.X = torch.zeros(4, 1)
            strategy.n_pool = 4
            strategy.net = torch.nn.Linear(1, 1, bias=False)
            strategy.clf = torch.nn.Linear(1, 1, bias=False)
            strategy.device = torch.device('cpu')
            strategy.mmd_features = None
            strategy.fixed_feature_model = None
            strategy.get_embedding = lambda x, y: embeddings * strategy.clf.weight[0, 0].detach()
            return strategy
        first = make_strategy()
        with torch.no_grad():
            first.clf.weight.fill_(1.0)
        selected = first.query(1)
        features = first.mmd_features.clone()
        saved = first.state_dict()
        with torch.no_grad():
            first.clf.weight.fill_(2.0)
        np.testing.assert_array_equal(first.query(1), selected)
        torch.testing.assert_close(first.mmd_features, features)
        resumed = make_strategy()
        resumed.load_state_dict(saved)
        np.testing.assert_array_equal(resumed.query(1), selected)
        torch.testing.assert_close(resumed.mmd_features, features)


if __name__ == '__main__':
    unittest.main()
