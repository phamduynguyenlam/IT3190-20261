"""Run the retained acquisition pipeline sequentially across seeds."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run import parse_args


def main(argv=None):
    seed_parser = argparse.ArgumentParser(add_help=False)
    seed_parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    group, remaining = seed_parser.parse_known_args(argv)
    opts = parse_args(remaining)
    if opts.resume is not None:
        seed_parser.error('Resume individual runs with run.py')
    if len(group.seeds) != len(set(group.seeds)) or any(not 0 <= s < 2**32 for s in group.seeds):
        seed_parser.error('Seeds must be distinct integers in [0, 2**32)')
    output = opts.output.resolve() if opts.output else ROOT / 'results' / 'eagle_experiments'
    for seed in group.seeds:
        command = [sys.executable, str(ROOT / 'run.py')]
        values = vars(opts).copy()
        values.update(path=Path(opts.path).resolve(), seed=seed, output=output / f'{opts.data}_{opts.model}_eagle_{opts.sampling}_seed{seed}')
        for key, value in values.items():
            if value is not None:
                command.extend(['--' + key.replace('_', '-'), str(value)])
        print(subprocess.list2cmdline(command), flush=True)
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
