import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import run
from query_strategies.entropy_gradient import EntropyGradientSampling, gradient_farthest_first
from query_strategies.priors import build_prior

torch.set_num_threads(1)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        rng = np.random.default_rng(21)
        self.data = (rng.integers(0, 256, (24, 28, 28), dtype=np.uint8), torch.arange(24) % 10,
                     rng.integers(0, 256, (12, 28, 28), dtype=np.uint8), torch.arange(12) % 10)

    def tearDown(self):
        self.temporary.cleanup()

    def execute(self, name, extra=()):
        output = self.root / name
        argv = ['--nStart', '6', '--nQuery', '4', '--nEnd', '15', '--max-epochs', '1',
                '--nEmb', '8', '--seed', '7', '--device', 'cpu', '--top-k', '5',
                '--output', str(output), *extra]
        with patch.object(run, 'get_dataset', return_value=self.data), contextlib.redirect_stdout(io.StringIO()):
            run.main(argv)
        return torch.load(output / 'checkpoint.pt', weights_only=False), output

    def test_distances_match_explicit_gradients_and_handle_duplicates(self):
        rng = np.random.default_rng(14)
        h = rng.normal(size=(12, 5))
        p = rng.uniform(0.1, 1, (12, 3)); p /= p.sum(1, keepdims=True)
        residual = p - np.eye(3)[p.argmax(1)]
        gradients = (residual[:, :, None] * h[:, None, :]).reshape(12, -1)
        selected = [int(np.argmax((gradients ** 2).sum(1)))]
        while len(selected) < 7:
            remaining = np.setdiff1d(np.arange(12), selected)
            distance = ((gradients[remaining, None] - gradients[selected][None]) ** 2).sum(2).min(1)
            selected.append(int(remaining[np.argmax(distance)]))
        np.testing.assert_array_equal(gradient_farthest_first(h, p, 7), selected)
        np.testing.assert_array_equal(gradient_farthest_first(h * 0, p, 12), np.arange(12))

    def test_prior_ties_zero_probabilities_and_small_shortlist(self):
        p = np.array([[1., 0.], [.5, .5], [.5, .5], [.8, .2]])
        np.testing.assert_array_equal(build_prior('entropy-topk', 2).candidates(p, 1), [1, 2])
        self.assertEqual(len(build_prior('entropy-topk', 1).candidates(p, 3)), 3)
        with self.assertRaises(ValueError):
            build_prior('removed-prior', 2)

    def test_privacy_fixed_model_and_shortlist(self):
        query = EntropyGradientSampling.query
        def private_query(strategy, n):
            labels = strategy.Y
            before = {k: v.clone() for k, v in strategy.clf.state_dict().items()}
            strategy.Y = None
            try:
                selected = query(strategy, n)
            finally:
                strategy.Y = labels
            self.assertEqual(len(np.unique(selected)), n)
            self.assertFalse(strategy.idxs_lb[selected].any())
            indices = np.flatnonzero(~strategy.idxs_lb)
            _, p = strategy.get_embedding(strategy.X[indices], torch.zeros(len(indices), dtype=torch.long), True)
            candidates = indices[strategy.prior.candidates(p.numpy(), n)]
            self.assertTrue(np.isin(selected, candidates).all())
            for k, value in before.items():
                torch.testing.assert_close(value, strategy.clf.state_dict()[k], rtol=0, atol=0)
            return selected
        with patch.object(EntropyGradientSampling, 'query', private_query):
            saved, _ = self.execute('privacy')
        self.assertEqual(len(set(sum(saved['selections'], []))), 15)
        self.assertEqual(saved['history'][-1]['labeled'], 15)

    def test_resume_matches_uninterrupted_including_rng(self):
        full, _ = self.execute('full')
        partial, output = self.execute('resume', ['--rounds', '1'])
        self.assertEqual(len(partial['history']), 2)
        resumed, _ = self.execute('resume', ['--resume', str(output / 'checkpoint.pt')])
        self.assertEqual(full['selections'], resumed['selections'])
        self.assertEqual(full['config']['alg'], 'EAGLE')
        self.assertEqual(full['history'][-1]['alg'], 'EAGLE')
        self.assertEqual([r['accuracy'] for r in full['history']], [r['accuracy'] for r in resumed['history']])
        for k, value in full['model'].items():
            torch.testing.assert_close(value, resumed['model'][k], rtol=0, atol=0)
        self.assertTrue(torch.equal(full['rng']['torch'], resumed['rng']['torch']))
        with self.assertRaisesRegex(ValueError, 'configuration differs'):
            self.execute('resume', ['--top-k', '6', '--resume', str(output / 'checkpoint.pt')])

    def test_resume_checkpoint_with_historical_algorithm_name(self):
        saved, output = self.execute('historical-name', ['--rounds', '1'])
        saved['config']['alg'] = 'entropy-gradient'
        torch.save(saved, output / 'checkpoint.pt')
        resumed, _ = self.execute('historical-name', ['--resume', str(output / 'checkpoint.pt')])
        self.assertEqual(resumed['history'][-1]['labeled'], 15)
        self.assertEqual(resumed['config']['alg'], 'EAGLE')

    def test_random_shortlist_ablation_resume_and_config(self):
        full, _ = self.execute('random-full', ['--sampling', 'random'])
        _, directory = self.execute('random-resume', ['--sampling', 'random', '--rounds', '1'])
        resumed, _ = self.execute('random-resume', ['--sampling', 'random', '--resume', str(directory/'checkpoint.pt')])
        self.assertEqual(full['selections'], resumed['selections'])
        self.assertEqual(full['history'][-1]['sampling'], 'random')
        self.assertEqual(full['history'][-1]['candidate_pool_size'], 5)
        self.assertEqual(len(set(sum(full['selections'], []))), 15)
        for key, value in full['model'].items():
            torch.testing.assert_close(value, resumed['model'][key], rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, 'configuration differs'):
            self.execute('random-resume', ['--resume', str(directory/'checkpoint.pt')])
        all_pool, _ = self.execute('all-pool', ['--top-k', '10000', '--rounds', '1'])
        self.assertEqual(all_pool['history'][-1]['candidate_pool_size'], 18)

    def test_removed_flags_and_legacy_checkpoints_are_rejected(self):
        for flag in ['--alg', '--gradient-exploration', '--gradient-embedding', '--gradient-selection',
                     '--ocil-prior', '--epig-objective', '--val-per-round', '--dummy']:
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run.parse_args([flag, 'old'])
        saved, output = self.execute('legacy', ['--rounds', '1'])
        saved['config'].pop('pipeline_version')
        torch.save(saved, output / 'checkpoint.pt')
        with self.assertRaisesRegex(ValueError, 'Legacy checkpoint'):
            self.execute('legacy', ['--resume', str(output / 'checkpoint.pt')])

    def test_runner_forwards_only_shared_options(self):
        from scripts import run_experiments
        with patch.object(run_experiments.subprocess, 'run') as launch, contextlib.redirect_stdout(io.StringIO()):
            run_experiments.main(['--seeds', '1', '2', '--top-k', '300', '--output', str(self.root)])
        self.assertEqual(launch.call_count, 2)
        for call in launch.call_args_list:
            command = call.args[0]
            self.assertEqual(command[command.index('--prior') + 1], 'entropy-topk')
            self.assertEqual(command[command.index('--top-k') + 1], '300')
            self.assertNotIn('--alg', command)


if __name__ == '__main__':
    unittest.main()
