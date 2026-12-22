import unittest
import numpy as np
import torch

from query_strategies.logdet_sampling import design_inverse, update_design_inverse, LogDetSampling


class LogDetTests(unittest.TestCase):
    def test_rank_one_update_and_gain_match_direct_logdet(self):
        torch.manual_seed(1)
        embeddings = torch.randn(8, 4)
        labeled = np.array([True, True, False, False, False, False, False, False])
        h, inverse = design_inverse(embeddings, labeled, 0.3)
        matrix = 0.3 * torch.eye(4, dtype=torch.float64) + h[labeled].T @ h[labeled]
        for index in (3, 4, 6):
            point = h[index]
            expected_gain = torch.linalg.slogdet(matrix + torch.outer(point, point)).logabsdet - torch.linalg.slogdet(matrix).logabsdet
            torch.testing.assert_close(torch.log1p(point @ inverse @ point), expected_gain)
            before = float(point @ inverse @ point)
            inverse = update_design_inverse(inverse, point)
            matrix += torch.outer(point, point)
            torch.testing.assert_close(inverse, torch.linalg.inv(matrix))
            self.assertLess(float(point @ inverse @ point), before)

    def test_oracle_uses_only_selected_labels_and_preserves_task_head(self):
        strategy = LogDetSampling.__new__(LogDetSampling)
        strategy.n_pool, strategy.n_classes = 8, 2
        strategy.X = torch.zeros(8, 1)
        strategy.Y = torch.full((8,), -999)
        strategy.idxs_lb = np.array([True, True, False, False, False, False, False, False])
        strategy.args = {'logdet_head_lr': 0.01}
        strategy.clf = torch.nn.Module()
        strategy.clf.linear = torch.nn.Linear(3, 2)
        embeddings = torch.randn(8, 3)
        probabilities = strategy.clf.linear(embeddings).softmax(1).detach()
        strategy.get_embedding = lambda *args, **kwargs: (embeddings, probabilities)
        original = strategy.clf.linear.weight.detach().clone()
        asked = []
        def oracle(index):
            self.assertFalse(strategy.idxs_lb[index])
            self.assertNotIn(index, asked)
            asked.append(index)
            return index % 2
        chosen = strategy.query(4, oracle)
        self.assertEqual(chosen.tolist(), asked)
        torch.testing.assert_close(strategy.clf.linear.weight, original, rtol=0, atol=0)
        self.assertTrue(np.isfinite(strategy.last_query_details['selected_gains']).all())


if __name__ == '__main__':
    unittest.main()
