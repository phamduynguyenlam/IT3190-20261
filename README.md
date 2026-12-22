# EAGLE: entropy-aware gradient learning for exploration

**EAGLE** is the name of the retained pipeline: **entropy-top-k prior + raw pseudo-gradient farthest-first**. "Exploration" refers to spreading selected points through gradient space; the main run selects its entire batch deterministically. Training and evaluation share one task model pipeline; no utility network, replay, reference loss, oracle, MC acquisition, facility objective or alternative gradient representation is exposed.

## Environment

PowerShell:

```powershell
conda create -n prjml python=3.11 -y
conda activate prjml
python -m pip install -r requirements.txt
```

The installed PyTorch build must support your GPU to use CUDA. `--device auto` uses CUDA when available, otherwise CPU.

## Run

MNIST: 100 initial labels, batch 20, total budget 1,000 (45 acquisitions, 46 training rounds). Task weights reset to the same initialization every round; Adam, LR 0.001, dropout 0.5, at most 50 epochs. The pool is truncated to 10,000 before the initial labeled set is drawn.

```powershell
python run.py --data MNIST --model mlp --prior entropy-topk --top-k 500 --nStart 100 --nQuery 20 --nEnd 1000 --trunc 10000 --nEmb 128 --lr 0.001 --dropout 0.5 --max-epochs 50 --seed 1 --device auto --output results/mnist_eagle_seed1
```

```powershell
python scripts/run_experiments.py --data MNIST --model mlp --prior entropy-topk --top-k 500 --seeds 0 1 2 --output results/eagle_comparison
```

CIFAR10 defaults are 500 initial / 500 per acquisition / 5,000 total. Example:

```powershell
python run.py --data CIFAR10 --model resnet --prior entropy-topk --top-k 2500 --trunc -1 --aug 1 --seed 0 --output results/cifar10_eagle_seed0
```

`--rounds 1` performs one acquisition after initial training. `--nEnd` includes initial labels. The last batch is clipped to the remaining budget. `--trunc -1` uses all training inputs. Use a fresh output directory for a fresh experiment.

## Acquisition

1. Infer probabilities p and embeddings h over the unlabeled pool in eval mode, without hidden labels.
2. The prior returns entropy-top-k candidates using `H(p)=-sum p log p`. Ties follow pool index. If k is smaller than the requested batch, expand the shortlist to fit it.
3. Build the geometry of `g(x)=vec((p-one_hot(argmax p)) h^T)`, the last-weight CE pseudo-gradient (bias excluded).
4. First select the largest gradient norm. Then repeatedly select the candidate maximizing its minimum squared Euclidean distance to points already selected in this batch. Cache those minimum distances; factorized dot products avoid full gradient tensors. Ties follow pool index and duplicate/zero gradients cannot produce repeated indices.
5. Reveal only selected labels and train the task model on accumulated labeled data.

No labels are revealed between points within the batch. The classifier remains fixed during acquisition. This is related to BADGE gradient-space diversity; the retained method adds entropy filtering and uses deterministic farthest-first instead of D-squared sampling. Accuracy improvement is empirical, not guaranteed.

## Prior interface

`query_strategies/priors.py` owns `PRIOR_REGISTRY` and `build_prior(name, top_k)`. A prior implements `candidates(probabilities, n)` and returns local candidate offsets. Only `entropy-topk` is currently registered. Add a factory there to extend priors; the CLI discovers names from the registry. Acquisition does not contain prior-specific branches. Setting top-k at least as large as the pool is the full-pool gradient ablation.

## Results and resume

Each run saves `config.json`, `metrics.csv`, `selections.json`, `initial_pool.npz`, `acquisition_history.json` and `checkpoint.pt`. Metrics include test accuracy, train/acquisition/evaluation times, selected entropy, candidate count and within-batch nearest-neighbor diagnostics. Acquisition RNG is isolated from training. Checkpoints are written at completed rounds and contain model weights, label mask, selections and RNG state.

Resume with the same model/training/pool/prior options:

```powershell
python run.py --data MNIST --model mlp --prior entropy-topk --top-k 500 --seed 1 --resume results/mnist_eagle_seed1/checkpoint.pt
```

The cleaned checkpoint schema intentionally rejects legacy experimental checkpoints instead of silently translating removed flags. Existing result/log files remain readable and are not deleted. Removed flags such as `--alg`, `--ocil-*`, `--gradient-*`, `--epig-*` and validation-budget flags are not accepted. Do not use legacy notebooks/commands with this entry point.

Plot saved runs, including old baseline results with different final budgets:

```powershell
python plot.py --results results/mnist_baselines_b20_budget1000 results/eagle_comparison --budget 1000 --output results/eagle_comparison.png
```

Plots group directories sharing a name before `_seedN`; curves show the mean. Use matching dataset/model/training settings for scientific comparisons; the plot only checks dataset identity and does not establish comparability automatically.

Regenerate the two MNIST slide figures, using completed seeds 0--4:

```powershell
python plot.py --mnist-slides
```

This overwrites `slides/mnist_ablation.pdf` and `slides/mnist_baselines.pdf`. The command checks that all required runs reached 1,000 labels.

## Verification

```powershell
python -m unittest discover -s tests
```

Tests cover explicit gradient distances, entropy filtering/ties, hidden-label isolation, frozen task parameters during acquisition, non-divisible budgets, resume equivalence, removed flags, runner forwarding and plotting historical runs. A synthetic before/after comparison also checks the retained pipeline against the pre-refactor implementation. No full multi-seed experiment is launched automatically.

## Matched ablations (no exploration quota)

The default `--sampling gradient` selects all query points by pseudo-gradient farthest-first; no random images are appended. `--sampling random` is an explicit ablation selecting all query points uniformly without replacement inside the prior shortlist, with no utility model or warm-up. Both use the same train/evaluate/RNG pipeline and initial pool. To remove entropy filtering while retaining gradient selection, set `--top-k 10000` for a pool truncated to 10000 (or at least the actual pool size for another setting).

Old seed 0/1 main-run directories have been renamed to `mnist_entropy_top500_gradient_seed0` and `mnist_entropy_top500_gradient_seed1`. Historical logs/configs may retain their original recorded output names; their weights/selections are unchanged. Deleted matching ablation runs were not tracked in Git; the older tracked 18+2 shortlist-random experiment is not a matching 20/20 ablation and is not restored as one.

New runs record `alg: EAGLE` in config and metrics. Existing result directories and old `entropy-gradient` metrics keep their historical names and values. Checkpoints from the same `prior-gradient-v1` pipeline can resume after the naming change.

PowerShell, complete main seeds 2?4:

```powershell
foreach ($seed in 2,3,4) {
    python run.py --data MNIST --model mlp --prior entropy-topk --top-k 500 --nStart 100 --nQuery 20 --nEnd 1000 --trunc 10000 --nEmb 128 --lr 0.001 --dropout 0.5 --max-epochs 50 --seed $seed --device auto --output "results/mnist_entropy_top500_gradient_seed$seed"
    if ($LASTEXITCODE -ne 0) { throw "Main run failed: seed $seed" }
}
```

Ablations for all seeds 0?4, sequentially:

```powershell
foreach ($seed in 0,1,2,3,4) {
    python run.py --data MNIST --model mlp --prior entropy-topk --top-k 10000 --sampling gradient --nStart 100 --nQuery 20 --nEnd 1000 --trunc 10000 --nEmb 128 --lr 0.001 --dropout 0.5 --max-epochs 50 --seed $seed --device auto --output "results/mnist_gradient_fullpool_seed$seed"
    if ($LASTEXITCODE -ne 0) { throw "Full-pool ablation failed: seed $seed" }
    python run.py --data MNIST --model mlp --prior entropy-topk --top-k 500 --sampling random --nStart 100 --nQuery 20 --nEnd 1000 --trunc 10000 --nEmb 128 --lr 0.001 --dropout 0.5 --max-epochs 50 --seed $seed --device auto --output "results/mnist_entropy_top500_random_seed$seed"
    if ($LASTEXITCODE -ne 0) { throw "Shortlist-random ablation failed: seed $seed" }
}
```

These are commands for the user to launch; integration/tests do not launch full training runs. Fresh runs refuse existing checkpoints; resume the individual run with identical settings instead of overwriting it.
