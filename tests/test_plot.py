import json
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest
import plot

class PlotTests(unittest.TestCase):
    def test_historical_runs_different_budgets_and_seed_aggregation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name, end in [('gradient_seed0', 3), ('gradient_seed1', 4), ('entropy_seed0', 2)]:
                directory = root / name
                directory.mkdir()
                (directory / 'config.json').write_text(json.dumps(dict(seed=int(name[-1]), data='MNIST')))
                (directory / 'metrics.csv').write_text('labeled,accuracy\n' +
                    ''.join(f'{n},{0.7+n/100}\n' for n in range(1, end + 1)))
            frame = plot.load_runs([root], budget=3)
            self.assertEqual(max(r['labeled'] for r in frame), 3)
            self.assertEqual({r['run'] for r in frame}, {'gradient', 'entropy'})
            self.assertEqual(sum(r['run'] == 'gradient' for r in frame), 6)
            subprocess.run([sys.executable, str(Path(plot.__file__).resolve()), '--results', str(root),
                            '--budget', '3', '--output', str(root/'plot.png')],
                           check=True, capture_output=True, text=True)
            self.assertTrue((root/'plot.png').exists())
