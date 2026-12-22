import argparse
import gc
import json
import math
import os
from pathlib import Path
import pickle
import time
from copy import deepcopy

# Avoid loading a second Intel OpenMP runtime through Conda MKL on Windows.
if os.name == 'nt':
    os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from sklearn.preprocessing import LabelEncoder

from acquisition_policy import AcquisitionPolicy
from distribution_fit import pool_features, mmd_squared
from batch_diversity import batch_diversity_metrics
from dataset import get_dataset, get_handler
from models import MLP, LinearModel
from pool_state import PoolState
import resnet
import vgg
from experiment import (seed_everything, validate_query, data_fingerprint,
                        restore_rng, save_round, validate_resume, acquisition_rng)
from query_strategies import (RandomSampling, BadgeSampling, BaselineSampling,
    LeastConfidence, MarginSampling, EntropySampling, CoreSet,
    ActiveLearningByLearning, BaitSampling, BALDDropout)
from query_strategies.neural_acquisition import NeuralAcquisitionStrategy
from query_strategies.conditional_improvement import ConditionalImprovementStrategy
from query_strategies.point_loss import PointLossRanking
from query_strategies.oracle_max_loss import OracleMaxLoss
from query_strategies.decal_no_classifier import DecalNoClassifierStrategy
from query_strategies.mmd_herding import MMDHerding
from query_strategies.logdet_sampling import LogDetSampling
from query_strategies.ocil_alignment import GradientAlignmentStrategy


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--alg', help='acquisition algorithm', default='rand',
                        choices=['rand', 'entropy', 'coreset', 'badge', 'bald',
                                 'conf', 'marg', 'bait', 'baseline', 'albl', 'acquisition',
                                 'decal', 'decal-no-classifier', 'herding', 'logdet', 'ocil'])
    parser.add_argument('--did', help='openML dataset index, if any', type=int, default=0)
    parser.add_argument('--lr', help='learning rate', type=float, default=None)
    parser.add_argument('--model', choices=['mlp', 'resnet', 'vgg', 'lin'], default=None)
    parser.add_argument('--path', help='data path', type=str, default='data')
    parser.add_argument('--data', help='dataset (non-openML)', type=str, default='MNIST')
    parser.add_argument('--nQuery', help='labels opened each round (MNIST: 100, CIFAR10: 500)', type=int, default=None)
    parser.add_argument('--nStart', help='initial labels (MNIST: 100, CIFAR10: 500)', type=int, default=None)
    parser.add_argument('--nEnd', help='total label budget, including validation labels when enabled', type=int, default=None)
    parser.add_argument('--nEmb', help='number of embedding dims (mlp)', type=int, default=128)
    parser.add_argument('--rounds', help='acquisition rounds after initial training (0 uses nEnd budget)', type=int, default=0)
    parser.add_argument('--trunc', help='dataset truncation (-1 disables truncation)', type=int, default=None)
    parser.add_argument('--aug', help='do augmentation (for cifar)', type=int, default=None)
    parser.add_argument('--dummy', help='dummy input for indexing replicates', type=int, default=1)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--max-epochs', type=int, default=None,
                        help='hard epoch limit per training round (defaults to dataset n_epoch)')
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--resume', type=Path, default=None, help='trusted checkpoint.pt to resume')
    parser.add_argument('--dropout', type=float, default=None)
    parser.add_argument('--n-drop', type=int, default=20)
    parser.add_argument('--val-per-round', type=int, default=None,
                        help='validation labels per round, included in budget (acquisition: 2, others: 0)')
    parser.add_argument('--acq-hidden', type=int, default=32)
    parser.add_argument('--acq-lr', type=float, default=0.0003)
    parser.add_argument('--acq-temperature', type=float, default=1.0)
    parser.add_argument('--acq-baseline-decay', type=float, default=0.9)
    parser.add_argument('--acq-ppo-epochs', type=int, default=5)
    parser.add_argument('--acq-clip-eps', type=float, default=0.1)
    parser.add_argument('--acq-target-kl', type=float, default=0.01)
    parser.add_argument('--ocil-hidden', type=int, default=32)
    parser.add_argument('--ocil-hidden2', type=int, default=None,
                        help='second hidden width of DECAL utility MLP (default: same as --ocil-hidden)')
    parser.add_argument('--ocil-feature-source', choices=['statistics', 'task', 'fixed', 'task-embedding'],
                        default='statistics', help='append task or fixed-encoder embedding and reference mean/std')
    parser.add_argument('--ocil-lr', type=float, default=0.001)
    parser.add_argument('--ocil-epochs', type=int, default=10)
    parser.add_argument('--ocil-replay-size', type=int, default=2048)
    parser.add_argument('--ocil-minibatch', type=int, default=64)
    parser.add_argument('--ocil-warmup-rounds', type=int, default=3)
    parser.add_argument('--ocil-objective', choices=['classification', 'regression', 'ranking'],
                        default='classification',
                        help='acquisition learner objective (default: classification)')
    parser.add_argument('--ocil-ranking-loss', choices=['logistic', 'margin'], default='logistic')
    parser.add_argument('--ocil-ranking-margin', type=float, default=1.0)
    parser.add_argument('--ocil-ranking-min-gap', type=float, default=0.0)
    parser.add_argument('--ocil-utility-direction', choices=['decrease', 'increase'], default='decrease')
    parser.add_argument('--ocil-prior',
                        choices=['badge', 'entropy', 'entropy-topk', 'uniform'],
                        default=None, help='acquisition prior (default: entropy)')
    parser.add_argument('--ocil-top-k', type=int, default=None,
                        help='candidate count for the entropy-topk prior (default: 100)')
    parser.add_argument('--ocil-guidance-power', type=float, default=None,
                        help='power applied to classifier guidance (default: 1.0)')
    parser.add_argument('--ocil-virtual-lr', type=float, default=None,
                        help='virtual last-layer SGD learning rate (default: 0.01)')
    parser.add_argument('--ocil-virtual-steps', type=int, default=1,
                        help='virtual head SGD steps per prefix (default: 1)')
    parser.add_argument('--ocil-target', choices=['median', 'sign'], default=None,
                        help='binary target rule (default: sign)')
    parser.add_argument('--ocil-floor', type=float, default=0.2)
    parser.add_argument('--ocil-exploration', type=float, default=0.1)
    parser.add_argument('--ocil-selection', choices=['badge'], default='badge')
    parser.add_argument('--ocil-use-labeled-distance', type=int, choices=[0, 1], default=1)
    parser.add_argument('--ocil-utility', choices=['full-batch-loo', 'sequential-prefix', 'single-point', 'point-loss'],
                        default=None)
    parser.add_argument('--ocil-point-loss-history', type=int, default=0)
    parser.add_argument('--ocil-point-loss-sampling',
                        choices=['percentile', 'topk-random', 'shortlist-ranking', 'shortlist-random'],
                        default='percentile')
    parser.add_argument('--ocil-oracle', choices=['off', 'prior-only', 'oracle-decal', 'oracle-only', 'oracle-max-loss'],
                        default='off', help='offline DECAL oracle experiment variant')
    parser.add_argument('--ocil-batch-context', choices=['none', 'gradient-summary'],
                        default=None)
    parser.add_argument('--ocil-reference', choices=['archive', 'future', 'historical-cross'], default='archive')
    parser.add_argument('--ocil-future-rounds', type=int, default=3)
    parser.add_argument('--ocil-history-states', type=int, default=3)
    parser.add_argument('--ocil-observe-per-query', action='store_true')
    parser.add_argument('--ocil-debug-pool', action='store_true',
                        help='offline full-unlabeled-pool utility diagnostics at empty prefix')
    parser.add_argument('--mmd-eval', action='store_true', help='log fixed-feature MMD for this run')
    parser.add_argument('--mmd-dim', type=int, default=256)
    parser.add_argument('--mmd-bandwidth', type=float, default=7.0)
    parser.add_argument('--mmd-feature-source', choices=['pixel', 'task', 'fixed'], default='pixel')
    parser.add_argument('--mmd-embedding-bandwidth', type=float, default=1.0)
    parser.add_argument('--mmd-l2-normalize', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--logdet-lambda', type=float, default=1.0)
    parser.add_argument('--logdet-beta', type=float, default=1.0)
    parser.add_argument('--logdet-prior', choices=['uniform', 'entropy'], default='uniform')
    parser.add_argument('--logdet-uncertainty', choices=['uniform', 'entropy'], default='entropy')
    parser.add_argument('--logdet-head-lr', type=float, default=0.0,
                        help='positive value enables per-query oracle and temporary acquisition head SGD')
    opts = parser.parse_args(argv)
    # Match the existing CIFAR-10 ResNet baseline runs when options are omitted.
    cifar_defaults = opts.did == 0 and opts.data == 'CIFAR10'
    for key, cifar_value, other_value in (
        ('model', 'resnet', 'mlp'), ('lr', 0.001, 1e-4),
        ('trunc', -1, 10000), ('aug', 1, 0),
        ('dropout', 0.5, 0.0), ('max_epochs', 50, None),
    ):
        if getattr(opts, key) is None:
            setattr(opts, key, cifar_value if cifar_defaults else other_value)
    if (not math.isfinite(opts.ocil_ranking_margin) or opts.ocil_ranking_margin <= 0
            or not math.isfinite(opts.ocil_ranking_min_gap) or opts.ocil_ranking_min_gap < 0):
        parser.error('Invalid DECAL ranking margin or minimum utility gap')
    if (not math.isfinite(opts.logdet_lambda) or opts.logdet_lambda <= 0 or
            not math.isfinite(opts.logdet_beta) or opts.logdet_beta < 0 or
            not math.isfinite(opts.logdet_head_lr) or opts.logdet_head_lr < 0):
        parser.error('Invalid LogDet hyperparameters')
    if opts.logdet_head_lr > 0 and opts.alg != 'logdet':
        parser.error('--logdet-head-lr requires --alg logdet')
    if opts.alg == 'decal-no-classifier' and opts.ocil_objective != 'classification':
        parser.error('DECAL w/o Classifier has no acquisition objective')
    saved_checkpoint = None
    saved_config = {}
    if opts.resume:
        saved_checkpoint = torch.load(opts.resume, map_location='cpu', weights_only=False)
        saved_config = saved_checkpoint.get('config', {})
    if opts.alg == 'decal-no-classifier':
        if opts.ocil_prior not in (None, 'entropy', 'entropy-topk'):
            parser.error(
                'DECAL w/o Classifier requires --ocil-prior entropy or entropy-topk'
            )
        if opts.ocil_guidance_power not in (None, 0, 0.0):
            parser.error('DECAL w/o Classifier requires --ocil-guidance-power 0')
        opts.ocil_prior = opts.ocil_prior or 'entropy'
        opts.ocil_guidance_power = 0.0
    else:
        opts.ocil_prior = opts.ocil_prior or saved_config.get('ocil_prior', 'entropy')
        opts.ocil_guidance_power = (
            opts.ocil_guidance_power if opts.ocil_guidance_power is not None
            else saved_config.get('ocil_guidance_power', 1.0)
        )
    opts.ocil_top_k = (
        opts.ocil_top_k if opts.ocil_top_k is not None
        else saved_config.get('ocil_top_k', 100)
    )
    saved_utility = saved_config.get('ocil_utility', 'full-batch-loo')
    if saved_utility not in ('full-batch-loo', 'sequential-prefix', 'single-point', 'point-loss'):
        saved_utility = 'full-batch-loo'
    reference_oracle = opts.ocil_oracle in ('prior-only', 'oracle-decal', 'oracle-only')
    opts.ocil_utility = opts.ocil_utility or ('single-point' if reference_oracle else saved_utility)
    if opts.ocil_oracle == 'oracle-only':
        opts.ocil_prior = 'uniform'
    opts.ocil_batch_context = (opts.ocil_batch_context or
                               saved_config.get('ocil_batch_context',
                                                'gradient-summary' if opts.ocil_utility == 'sequential-prefix'
                                                else 'none'))
    opts.ocil_acquisition_version = (
        'oracle-max-loss-v1' if opts.ocil_oracle == 'oracle-max-loss'
        else 'sequential-gradient-summary-v1' if opts.ocil_utility == 'sequential-prefix'
        else 'entropy-topk-two-stage-v1' if opts.ocil_prior == 'entropy-topk'
        else 'standard-prior-v1'
    )
    opts.ocil_virtual_lr = (
        opts.ocil_virtual_lr if opts.ocil_virtual_lr is not None
        else saved_config.get('ocil_virtual_lr', 0.01)
    )
    if opts.ocil_target is None:
        opts.ocil_target = saved_config.get(
            'ocil_target',
            'median' if opts.alg not in ('decal', 'decal-no-classifier') else 'sign',
        )
    defaults = (500, 500, 5000) if opts.did == 0 and opts.data == 'CIFAR10' else (100, 100, 1000)
    if opts.alg == 'acquisition' and opts.did == 0 and opts.data == 'MNIST':
        defaults = (100, 20, 1000)
    if opts.val_per_round is None:
        opts.val_per_round = 2 if opts.alg == 'acquisition' else 0
    for key, value in zip(('nStart', 'nQuery', 'nEnd'), defaults):
        if getattr(opts, key) is None:
            setattr(opts, key, value)
    if opts.nStart < 1 or opts.nQuery < 1 or opts.nEnd < opts.nStart:
        parser.error('Require nStart >= 1, nQuery >= 1 and nEnd >= nStart')
    if opts.rounds < 0 or opts.workers < 0 or (opts.max_epochs is not None and opts.max_epochs < 1):
        parser.error('rounds/workers must be nonnegative and max-epochs positive')
    if opts.val_per_round < 0 or opts.val_per_round >= opts.nQuery:
        parser.error('val-per-round must be nonnegative and less than nQuery')
    if opts.trunc != -1 and opts.trunc < 1:
        parser.error('trunc must be -1 or positive')
    if opts.did < 0 or opts.nEmb < 1 or opts.lr <= 0 or opts.seed < 0:
        parser.error('Require did/seed >= 0, nEmb >= 1 and lr > 0')
    if not 0 <= opts.dropout < 1:
        parser.error('dropout must be in [0, 1)')
    if opts.n_drop < 2:
        parser.error('Require n-drop >= 2')
    if opts.alg == 'bald' and opts.dropout <= 0:
        parser.error('BALD requires --dropout > 0')
    if opts.alg == 'acquisition':
        if opts.val_per_round < 1 or opts.dropout <= 0:
            parser.error('acquisition requires --val-per-round > 0 and --dropout > 0')
    if opts.alg == 'decal' and opts.val_per_round != 0:
        parser.error('DECAL requires --val-per-round 0')
    if opts.alg == 'decal-no-classifier' and opts.val_per_round != 0:
        parser.error('DECAL w/o Classifier requires --val-per-round 0')
    if opts.alg == 'ocil':
        if (opts.val_per_round != 0 or opts.ocil_objective != 'classification' or
                opts.ocil_hidden2 is not None or opts.ocil_utility != 'full-batch-loo' or
                opts.ocil_virtual_steps != 1 or opts.ocil_prior not in ('entropy', 'badge') or
                opts.ocil_guidance_power != 1.0):
            parser.error('Original OCIL requires batch BADGE alignment, classification, default hidden2/virtual steps and no validation')
        opts.ocil_prior = 'badge'
        opts.ocil_alignment_version = GradientAlignmentStrategy.VERSION
    if ((opts.ocil_utility, opts.ocil_batch_context) not in
            (('full-batch-loo', 'none'), ('single-point', 'none'), ('point-loss', 'none'),
             ('sequential-prefix', 'gradient-summary'))):
        parser.error('Invalid --ocil-utility/--ocil-batch-context combination')
    if opts.ocil_future_rounds < 1:
        parser.error('--ocil-future-rounds must be positive')
    if opts.ocil_history_states < 1:
        parser.error('--ocil-history-states must be positive')
    if opts.ocil_observe_per_query and (opts.alg != 'decal' or
            opts.ocil_utility != 'sequential-prefix' or opts.ocil_reference != 'archive'):
        parser.error('--ocil-observe-per-query requires DECAL sequential-prefix archive')
    if opts.ocil_virtual_steps < 1 or (opts.ocil_virtual_steps > 1 and
            opts.alg == 'decal' and opts.ocil_utility == 'full-batch-loo'):
        parser.error('Multiple virtual steps require DECAL sequential-prefix or single-point utility')
    if opts.ocil_oracle == 'oracle-max-loss' and (opts.alg != 'decal' or opts.ocil_observe_per_query
                                               or opts.ocil_debug_pool):
        parser.error('Maximum-loss oracle requires --alg decal and batch acquisition without --ocil-debug-pool')
    if reference_oracle and (opts.alg != 'decal' or opts.ocil_utility != 'single-point'
            or opts.ocil_prior not in ('entropy', 'uniform') or opts.ocil_objective == 'regression'
            or (opts.ocil_objective == 'classification' and opts.ocil_target != 'sign')):
        parser.error('Oracle experiment requires DECAL single-point, entropy/uniform prior and ranking or sign classification')
    if (opts.alg == 'herding' or opts.mmd_eval) and (opts.did > 0 or opts.data != 'MNIST'):
        parser.error('Fixed-feature MMD experiment currently requires MNIST')
    if (opts.mmd_dim < 2 or not math.isfinite(opts.mmd_bandwidth) or opts.mmd_bandwidth <= 0
            or not math.isfinite(opts.mmd_embedding_bandwidth) or opts.mmd_embedding_bandwidth <= 0):
        parser.error('Invalid MMD dimension/bandwidth')
    if opts.ocil_hidden2 is not None and opts.ocil_hidden2 < 1:
        parser.error('--ocil-hidden2 must be positive')
    point_loss = opts.ocil_utility == 'point-loss'
    if point_loss and (opts.alg != 'decal' or opts.ocil_objective != 'ranking'
            or opts.ocil_ranking_loss != 'logistic' or opts.ocil_oracle != 'off'
            or opts.ocil_prior not in ('uniform', 'entropy', 'badge', 'entropy-topk')
            or opts.ocil_feature_source not in ('statistics', 'task-embedding')):
        parser.error('Point-loss requires DECAL logistic ranking and statistics/task-embedding features')
    shortlist_sampling = opts.ocil_point_loss_sampling in ('shortlist-ranking', 'shortlist-random')
    if shortlist_sampling != (point_loss and opts.ocil_prior == 'entropy-topk'):
        parser.error('Point-loss entropy-topk requires shortlist-ranking or shortlist-random sampling')
    if opts.ocil_point_loss_history < 0 or (opts.ocil_point_loss_history and not point_loss):
        parser.error('--ocil-point-loss-history must be nonnegative and requires point-loss when positive')
    if opts.ocil_point_loss_sampling == 'topk-random' and (not point_loss or opts.ocil_prior != 'uniform'):
        parser.error('Top-k + random sampling requires point-loss with --ocil-prior uniform')
    if opts.ocil_feature_source == 'task-embedding' and not point_loss:
        parser.error('task-embedding requires point-loss utility')
    if opts.ocil_debug_pool and not (point_loss or (opts.alg == 'decal'
            and opts.ocil_utility == 'sequential-prefix' and opts.ocil_reference == 'archive'
            and opts.ocil_objective == 'classification')):
        parser.error('--ocil-debug-pool requires DECAL point-loss or sequential-prefix archive classification')
    if opts.alg != 'herding' and opts.mmd_feature_source != 'pixel':
        parser.error('--mmd-feature-source requires --alg herding')
    if opts.alg != 'decal' and opts.ocil_feature_source != 'statistics':
        parser.error('--ocil-feature-source requires --alg decal')
    if opts.ocil_reference == 'future' and (opts.alg != 'decal' or opts.ocil_utility != 'sequential-prefix'):
        parser.error('Future reference requires --alg decal --ocil-utility sequential-prefix')
    if opts.ocil_reference == 'historical-cross' and (opts.alg != 'decal' or opts.ocil_utility != 'sequential-prefix'):
        parser.error('Historical reference requires --alg decal --ocil-utility sequential-prefix')
    if (opts.alg == 'decal' and opts.ocil_utility == 'sequential-prefix'
            and (opts.ocil_objective != 'classification' or opts.ocil_target != 'sign')):
        parser.error('Sequential DECAL requires classification and sign targets')
    if opts.ocil_objective == 'ranking' and (opts.alg != 'decal' or opts.ocil_replay_size < 2):
        parser.error('Ranking requires --alg decal and replay capacity of at least two')
    if opts.ocil_utility_direction == 'increase' and (opts.alg != 'decal' or
            opts.ocil_objective != 'ranking' or opts.ocil_utility != 'single-point'):
        parser.error('Increasing reference loss requires DECAL ranking with single-point utility')
    if (opts.acq_hidden < 1 or not math.isfinite(opts.acq_lr) or opts.acq_lr <= 0
            or not math.isfinite(opts.acq_temperature) or opts.acq_temperature <= 0
            or not 0 <= opts.acq_baseline_decay < 1
            or opts.acq_ppo_epochs < 1
            or not math.isfinite(opts.acq_clip_eps) or not 0 < opts.acq_clip_eps < 1
            or not math.isfinite(opts.acq_target_kl) or opts.acq_target_kl <= 0):
        parser.error('Invalid acquisition/PPO hyperparameters')
    if (opts.ocil_hidden < 1 or opts.ocil_epochs < 1 or opts.ocil_replay_size < 1
            or opts.ocil_minibatch < 1 or opts.ocil_warmup_rounds < 0
            or opts.ocil_top_k < 1
            or not math.isfinite(opts.ocil_lr) or opts.ocil_lr <= 0
            or not math.isfinite(opts.ocil_floor) or not 0 <= opts.ocil_floor <= 1
            or not math.isfinite(opts.ocil_exploration)
            or not 0 <= opts.ocil_exploration <= 1
            or not math.isfinite(opts.ocil_guidance_power)
            or opts.ocil_guidance_power < 0
            or not math.isfinite(opts.ocil_virtual_lr)
            or opts.ocil_virtual_lr <= 0):
        parser.error('Invalid DECAL hyperparameters')
    if (opts.alg in ('decal', 'decal-no-classifier')
            and opts.ocil_prior == 'entropy-topk'
            and opts.ocil_top_k < math.floor((1.0 - opts.ocil_exploration) * opts.nQuery)):
        parser.error('--ocil-top-k must cover the entropy-topk exploitation quota')
    if opts.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable; use --device cpu or auto')
    seed_everything(opts.seed)
    print(opts, flush=True)

    # parameters
    NUM_INIT_LB = opts.nStart
    NUM_QUERY = opts.nQuery
    DATA_NAME = opts.data

    # regularization settings for bait
    opts.lamb = 1
    if 'CIFAR' in opts.data: opts.lamb = 1e-2

    # non-openml data defaults
    args_pool = {'MNIST':
                    {'n_epoch': 10, 'transform': transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]),
                     'loader_tr_args':{'batch_size': 64, 'num_workers': 1},
                     'loader_te_args':{'batch_size': 1000, 'num_workers': 1},
                     'optimizer_args':{'lr': 0.01, 'momentum': 0.5}},
                'FashionMNIST':
                    {'n_epoch': 10, 'transform': transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]),
                     'loader_tr_args':{'batch_size': 64, 'num_workers': 1},
                     'loader_te_args':{'batch_size': 1000, 'num_workers': 1},
                     'optimizer_args':{'lr': 0.01, 'momentum': 0.5}},
                'SVHN':
                    {'n_epoch': 20, 'transform': transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970))]),
                     'loader_tr_args':{'batch_size': 64, 'num_workers': 1},
                     'loader_te_args':{'batch_size': 1000, 'num_workers': 1},
                     'optimizer_args':{'lr': 0.01, 'momentum': 0.5}},
                'CIFAR10':
                    {'n_epoch': 3, 'transform': transforms.Compose([
                         transforms.RandomCrop(32, padding=4),
                         transforms.RandomHorizontalFlip(),
                         transforms.ToTensor(),
                         transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
                     ]),
                     'loader_tr_args':{'batch_size': 128, 'num_workers': 1},
                     'loader_te_args':{'batch_size': 1000, 'num_workers': 1},
                     'optimizer_args':{'lr': 0.05, 'momentum': 0.3},
                     'transformTest': transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))])}
                    }
    opts.nClasses = 10
    if opts.aug == 0:
        args_pool['CIFAR10']['transform'] =  args_pool['CIFAR10']['transformTest'] # remove data augmentation
    args_pool['MNIST']['transformTest'] = args_pool['MNIST']['transform']
    args_pool['FashionMNIST']['transformTest'] = args_pool['FashionMNIST']['transform']
    args_pool['SVHN']['transformTest'] = args_pool['SVHN']['transform']

    if opts.did == 0:
        if DATA_NAME not in args_pool:
            parser.error('Unknown dataset: ' + DATA_NAME)
        args = args_pool[DATA_NAME]
    if not os.path.exists(opts.path):
        os.makedirs(opts.path)

    pool_original_indices = None
    # load openml dataset if did is supplied
    if opts.did > 0:
        data = pickle.load(open('oml/data_' + str(opts.did) + '.pk', 'rb'))['data']
        X = np.asarray(data[0])
        y = np.asarray(data[1])
        y = LabelEncoder().fit(y).transform(y)
        opts.nClasses = int(max(y) + 1)
        nSamps, opts.dim = np.shape(X)
        testSplit = .1
        original_order = np.random.permutation(nSamps)
        X = X[original_order]
        y = y[original_order]


        split =int((1. - testSplit) * nSamps)
        while True:
            train_subset = np.random.permutation(split)
            if len(train_subset) > 50000: train_subset = train_subset[:50000]
            X_tr = X[:split]
            X_tr = X_tr[train_subset]
            X_tr = torch.Tensor(X_tr)
            pool_original_indices = original_order[:split][train_subset]

            y_tr = y[:split]
            y_tr = y_tr[train_subset]
            Y_tr = torch.Tensor(y_tr).long()

            X_te = torch.Tensor(X[split:])
            Y_te = torch.Tensor(y[split:]).long()

            if len(np.unique(Y_tr)) == opts.nClasses: break


        args = {'transform':transforms.Compose([transforms.ToTensor()]),
                'n_epoch':10,
                'loader_tr_args':{'batch_size': 128, 'num_workers': 1},
                'loader_te_args':{'batch_size': 1000, 'num_workers': 1},
                'optimizer_args':{'lr': 0.01, 'momentum': 0},
                'transformTest':transforms.Compose([transforms.ToTensor()])}
        handler = get_handler('other')

    # load non-openml dataset
    else:
        X_tr, Y_tr, X_te, Y_te = get_dataset(DATA_NAME, opts.path)
        opts.dim = np.shape(X_tr)[1:]
        handler = get_handler(opts.data)


    if pool_original_indices is None:
        pool_original_indices = np.arange(len(X_tr), dtype=np.int64)
    if opts.trunc != -1:
       inds = np.random.permutation(len(X_tr))[:opts.trunc]
       pool_original_indices = pool_original_indices[inds]
       X_tr = X_tr[inds]
       Y_tr = Y_tr[inds]
    args['lr'] = opts.lr
    args['modelType'] = opts.model
    args['lamb'] = opts.lamb
    args['device'] = opts.device
    args['n_classes'] = opts.nClasses
    args['n_drop'] = opts.n_drop
    args['ocil_target'] = opts.ocil_target
    args['ocil_warmup_rounds'] = opts.ocil_warmup_rounds
    args['ocil_use_labeled_distance'] = opts.ocil_use_labeled_distance
    args['ocil_floor'] = opts.ocil_floor
    args['ocil_exploration'] = opts.ocil_exploration
    args['ocil_epochs'] = opts.ocil_epochs
    args['ocil_minibatch'] = opts.ocil_minibatch
    args['ocil_lr'] = opts.ocil_lr
    args['ocil_hidden'] = opts.ocil_hidden
    args['ocil_hidden2'] = opts.ocil_hidden2
    args['ocil_feature_source'] = opts.ocil_feature_source
    args['ocil_point_loss_history'] = opts.ocil_point_loss_history
    args['ocil_point_loss_sampling'] = opts.ocil_point_loss_sampling
    args['ocil_replay_size'] = opts.ocil_replay_size
    args['ocil_prior'] = opts.ocil_prior
    args['ocil_objective'] = opts.ocil_objective
    args['ocil_utility_direction'] = opts.ocil_utility_direction
    args['ocil_oracle'] = opts.ocil_oracle
    for key in ('ocil_ranking_loss', 'ocil_ranking_margin', 'ocil_ranking_min_gap'):
        args[key] = getattr(opts, key)
    args['ocil_top_k'] = opts.ocil_top_k
    args['ocil_utility'] = opts.ocil_utility
    args['ocil_batch_context'] = opts.ocil_batch_context
    args['ocil_reference'] = opts.ocil_reference
    args['ocil_future_rounds'] = opts.ocil_future_rounds
    args['ocil_history_states'] = opts.ocil_history_states
    args['ocil_observe_per_query'] = opts.ocil_observe_per_query
    args['ocil_debug_pool'] = opts.ocil_debug_pool
    args['ocil_guidance_power'] = opts.ocil_guidance_power
    args['ocil_virtual_lr'] = opts.ocil_virtual_lr
    args['ocil_virtual_steps'] = opts.ocil_virtual_steps
    args['mmd_feature_source'] = opts.mmd_feature_source
    args['mmd_embedding_bandwidth'] = opts.mmd_embedding_bandwidth
    args['mmd_l2_normalize'] = opts.mmd_l2_normalize
    args['mmd_dim'] = opts.mmd_dim
    args['seed'] = opts.seed
    for key in ('logdet_lambda', 'logdet_beta', 'logdet_prior', 'logdet_uncertainty', 'logdet_head_lr'):
        args[key] = getattr(opts, key)
    if opts.alg == 'logdet' and opts.val_per_round != 0:
        parser.error('LogDet requires --val-per-round 0')
    if opts.max_epochs is not None:
        args['max_epochs'] = opts.max_epochs
    args['loader_tr_args']['num_workers'] = opts.workers
    args['loader_te_args']['num_workers'] = opts.workers
    if opts.model in ('resnet', 'vgg') and (opts.did > 0 or opts.data not in ('CIFAR10', 'SVHN')):
        parser.error('ResNet/VGG require 3-channel 32x32 inputs (CIFAR10 or SVHN)')

    # start experiment
    n_pool = len(Y_tr)
    n_test = len(Y_te)
    if opts.nStart > n_pool:
        parser.error('nStart exceeds pool size')
    budget = min(opts.nEnd, n_pool)
    args['nEnd'] = budget
    NUM_ROUND = math.ceil((budget - NUM_INIT_LB) / NUM_QUERY)
    if opts.rounds:
        NUM_ROUND = min(NUM_ROUND, opts.rounds)
    pool_state = None
    if opts.val_per_round:
        pool_state = PoolState(
            n_pool, opts.seed, opts.nStart, original_indices=pool_original_indices
        )
        if opts.nStart > len(pool_state.train_positions):
            parser.error('nStart exceeds the training candidate pool')
        print('number of train candidates: {}'.format(len(pool_state.train_positions)), flush=True)
        print('number of validation candidates: {}'.format(len(pool_state.validation_positions)), flush=True)
        X_pool = X_tr[pool_state.train_positions]
        Y_pool = torch.as_tensor(Y_tr)[pool_state.train_positions]
        idxs_lb = pool_state.train_mask
    else:
        X_pool, Y_pool = X_tr, Y_tr
        idxs_lb = np.zeros(n_pool, dtype=bool)
        idxs_tmp = np.arange(n_pool)
        np.random.default_rng(opts.seed).shuffle(idxs_tmp)
        idxs_lb[idxs_tmp[:NUM_INIT_LB]] = True
    print('number of labeled train pool: {}'.format(int(idxs_lb.sum())), flush=True)
    print('number of unlabeled train pool: {}'.format(len(idxs_lb) - int(idxs_lb.sum())), flush=True)
    print('number of testing pool: {}'.format(n_test), flush=True)

    # load specified network
    if opts.model == 'mlp':
        net = MLP(opts.dim, emb_size=opts.nEmb, num_classes=opts.nClasses, dropout=opts.dropout)
    elif opts.model == 'resnet':
        net = resnet.ResNet(resnet.BasicBlock, [2, 2, 2, 2], num_classes=opts.nClasses, dropout=opts.dropout)
    elif opts.model == 'vgg':
        net = vgg.VGG('VGG16', num_classes=opts.nClasses, dropout=opts.dropout)
    elif opts.model == 'lin':
        dim = np.prod(list(X_tr.shape[1:]))
        net = LinearModel(dim, num_classes=opts.nClasses, dropout=opts.dropout)
    else:
        print('choose a valid model - mlp, resnet, or vgg', flush=True)
        raise ValueError

    if opts.did > 0 and opts.model != 'mlp':
        print('openML datasets only work with mlp', flush=True)
        raise ValueError

    if type(X_pool[0]) is not np.ndarray:
        X_pool = X_pool.numpy()
    if type(X_tr[0]) is not np.ndarray:
        X_tr = X_tr.numpy()
    mmd_features = (pool_features(X_pool, opts.seed, opts.mmd_dim, opts.mmd_bandwidth)
                    if opts.alg == 'herding' or opts.mmd_eval else None)
    if mmd_features is not None:
        args['mmd_features'] = mmd_features

    # set up the specified sampler
    if opts.alg == 'rand': # random sampling
        strategy = RandomSampling(X_pool, Y_pool, idxs_lb, net, handler, args)
    elif opts.alg == 'herding':
        strategy = MMDHerding(X_pool, Y_pool, idxs_lb, net, handler, args)
    elif opts.alg == 'logdet':
        strategy = LogDetSampling(X_pool, Y_pool, idxs_lb, net, handler, args)
    elif opts.alg == 'bald':
        strategy = BALDDropout(X_pool, Y_pool, idxs_lb, net, handler, args, n_drop=opts.n_drop)
    elif opts.alg == 'bait': # bait sampling
        strategy = BaitSampling(X_pool, Y_pool, idxs_lb, net, handler, args)
    elif opts.alg == 'conf': # confidence-based sampling
        strategy = LeastConfidence(X_pool, Y_pool, idxs_lb, net, handler, args)
    elif opts.alg == 'marg': # margin-based sampling
        strategy = MarginSampling(X_pool, Y_pool, idxs_lb, net, handler, args)
    elif opts.alg == 'badge': # batch active learning by diverse gradient embeddings
        strategy = BadgeSampling(X_pool, Y_pool, idxs_lb, net, handler, args)
    elif opts.alg == 'coreset': # coreset sampling
        strategy = CoreSet(X_pool, Y_pool, idxs_lb, net, handler, args)
    elif opts.alg == 'entropy': # entropy-based sampling
        strategy = EntropySampling(X_pool, Y_pool, idxs_lb, net, handler, args)
    elif opts.alg == 'baseline': # badge but with k-DPP sampling instead of k-means++
        strategy = BaselineSampling(X_pool, Y_pool, idxs_lb, net, handler, args)
    elif opts.alg == 'albl': # active learning by learning
        albl_list = [LeastConfidence(X_pool, Y_pool, idxs_lb, net, handler, args),
            CoreSet(X_pool, Y_pool, idxs_lb, net, handler, args)]
        strategy = ActiveLearningByLearning(X_pool, Y_pool, idxs_lb, net, handler, args, strategy_list=albl_list, delta=0.1)
    elif opts.alg == 'acquisition':
        strategy = NeuralAcquisitionStrategy(X_pool, Y_pool, idxs_lb, net, handler, args)
    elif opts.alg == 'decal' and opts.ocil_oracle == 'oracle-max-loss':
        strategy = OracleMaxLoss(X_pool, Y_pool, idxs_lb, net, handler, args)
    elif opts.alg == 'decal':
        with acquisition_rng(opts.seed, 0x0C11):
            strategy_class = PointLossRanking if point_loss else ConditionalImprovementStrategy
            strategy = strategy_class(
                X_pool, Y_pool, idxs_lb, net, handler, args
            )
    elif opts.alg == 'ocil':
        with acquisition_rng(opts.seed, 0x0C11):
            strategy = GradientAlignmentStrategy(X_pool, Y_pool, idxs_lb, net, handler, args)
    elif opts.alg == 'decal-no-classifier':
        with acquisition_rng(opts.seed, 0x0C11):
            strategy = DecalNoClassifierStrategy(
                X_pool, Y_pool, idxs_lb, net, handler, args
            )
    else:
        print('choose a valid acquisition function', flush=True)
        raise ValueError

    # print info
    if opts.did > 0: DATA_NAME='OML' + str(opts.did)
    print(DATA_NAME, flush=True)
    print(type(strategy).__name__, flush=True)

    if type(X_te) == torch.Tensor: X_te = X_te.numpy()

    # Checkpoints contain completed rounds only, without feature caches or graphs.
    opts.rng_protocol = 'isolated-acquisition-v1'
    if opts.alg == 'acquisition':
        opts.acquisition_version = AcquisitionPolicy.VERSION
    if opts.alg == 'logdet':
        opts.logdet_version = LogDetSampling.VERSION
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(opts).items()}
    if opts.alg == 'ocil':
        config['ocil_utility'] = 'alignment'
    variant = f'_{opts.ocil_oracle}' if opts.ocil_oracle != 'off' else ''
    output = opts.output or (opts.resume.parent if opts.resume else
        Path('results') / f'{DATA_NAME}_{opts.model}_{opts.alg}{variant}_seed{opts.seed}')
    output.mkdir(parents=True, exist_ok=True)
    fingerprint = data_fingerprint(X_tr, Y_tr, X_te, Y_te)
    history = []
    selections = ([np.flatnonzero(idxs_lb).tolist()] if pool_state is None else
                  [pool_state.initial_train_original_indices.tolist()])
    start_round = 0
    latest_val_ce = None
    policy = None
    acquisition_history = None
    improvement_state = strategy if opts.alg in ('decal', 'ocil') and opts.ocil_oracle == 'off' else None
    strategy_state = strategy if opts.alg in ('decal-no-classifier', 'herding') else None
    if opts.alg == 'acquisition':
        with acquisition_rng(opts.seed, 0xAC01):
            policy = AcquisitionPolicy(strategy.point_feature_dim, strategy.device,
                                       hidden=opts.acq_hidden, learning_rate=opts.acq_lr,
                                       temperature=opts.acq_temperature,
                                       baseline_decay=opts.acq_baseline_decay,
                                       ppo_epochs=opts.acq_ppo_epochs,
                                       clip_eps=opts.acq_clip_eps,
                                       target_kl=opts.acq_target_kl)
        acquisition_history = []
    elif opts.alg == 'decal':
        acquisition_history = []
    elif opts.alg == 'decal-no-classifier':
        acquisition_history = []
    elif opts.alg == 'logdet':
        acquisition_history = []
    elif opts.alg == 'ocil':
        acquisition_history = []
    if opts.resume:
        saved = saved_checkpoint
        validate_resume(saved, config, fingerprint)
        if pool_state is not None:
            if saved.get('pool_state') is None:
                raise ValueError('Resume checkpoint is missing pool state')
            pool_state.load_state_dict(saved['pool_state'])
            if not np.array_equal(saved['labeled'], pool_state.train_mask):
                raise ValueError('Checkpoint training mask differs from pool state')
        idxs_lb = saved['labeled'] if pool_state is None else pool_state.train_mask
        strategy.update(idxs_lb)
        strategy.clf = deepcopy(net).to(strategy.device)
        strategy.clf.load_state_dict(saved['model'])
        history, selections = saved['history'], saved['selections']
        start_round = history[-1]['round'] + 1
        labels_total = pool_state.labels_total if pool_state is not None else int(idxs_lb.sum())
        if budget < labels_total or NUM_ROUND < history[-1]['round']:
            parser.error('Resume budget/round limit is below the completed experiment')
        if policy is not None:
            if saved.get('acquisition') is None:
                raise ValueError('Resume checkpoint is missing acquisition policy state')
            policy.load_state_dict(saved['acquisition'])
            acquisition_history = saved.get('acquisition_history') or []
        if improvement_state is not None:
            if saved.get('improvement_state') is None:
                raise ValueError('Resume checkpoint is missing DECAL state')
            improvement_state.load_state_dict(saved['improvement_state'])
            acquisition_history = saved.get('acquisition_history') or []
        if opts.ocil_oracle != 'off':
            acquisition_history = saved.get('acquisition_history') or []
        if strategy_state is not None:
            if saved.get('strategy_state') is None:
                if not (opts.alg == 'herding' and opts.mmd_feature_source == 'pixel'):
                    raise ValueError('Resume checkpoint is missing strategy state')
            else:
                strategy_state.load_state_dict(saved['strategy_state'])
            acquisition_history = saved.get('acquisition_history') or []
        latest_val_ce = history[-1].get('val_ce_after')
        restore_rng(saved['rng'])
        save_round(output, strategy, config, fingerprint, history, selections,
                   pool_state, policy, acquisition_history,
                   improvement_state=improvement_state,
                   strategy_state=strategy_state)
    elif (output / 'checkpoint.pt').exists():
        parser.error('Output already has a checkpoint: use --resume or a new --output')
    (output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    np.savez(output / 'initial_pool.npz', initial_indices=np.asarray(selections[0]),
             fingerprint=fingerprint, seed=opts.seed)

    def sync_device():
        if strategy.device.type == 'cuda':
            torch.cuda.synchronize(strategy.device)

    def validation_cross_entropy(original_indices):
        if len(original_indices) == 0:
            return None
        positions = pool_state.positions_for_original(original_indices)
        targets = torch.as_tensor(Y_tr)[positions].long()
        dummy_targets = torch.zeros(len(positions), dtype=torch.long)
        logits = strategy.predict_prob(X_tr[positions], dummy_targets, exp=False)
        loss = F.cross_entropy(logits, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite validation cross-entropy')
        return float(loss.detach().cpu())

    for rd in range(start_round, NUM_ROUND + 1):
        acquisition_seconds = feature_seconds = sampling_seconds = policy_update_seconds = 0.0
        diversity_metrics = batch_diversity_metrics(torch.empty(0, 1))
        improvement_update_seconds = 0.0
        val_ce_before = val_ce_after = reward = None
        snapshot = trajectory = update_metrics = None
        acquisition_details = None
        selected_original_indices = np.empty(0, dtype=np.int64)
        if rd > 0:
            sync_device()
            started = time.perf_counter()
            if pool_state is None:
                n = min(NUM_QUERY, budget - int(idxs_lb.sum()), int((~idxs_lb).sum()))
                if n <= 0:
                    break
                with acquisition_rng(opts.seed, rd):
                    oracle_labels = {}
                    def oracle(index):
                        if index < 0 or index >= len(idxs_lb) or idxs_lb[index] or index in oracle_labels:
                            raise ValueError('Oracle queried an invalid or already labeled index')
                        oracle_labels[index] = int(Y_pool[index])
                        return oracle_labels[index]
                    per_query = opts.ocil_observe_per_query or (opts.alg == 'logdet' and opts.logdet_head_lr > 0)
                    if opts.ocil_oracle in ('oracle-decal', 'oracle-only', 'oracle-max-loss'):
                        proposed = strategy.query(n, oracle_pool_labels=Y_pool)
                    else:
                        proposed = strategy.query(n, oracle=oracle) if per_query else strategy.query(n)
                    q_idxs = validate_query(proposed, n, idxs_lb)
                    if per_query and set(q_idxs.tolist()) != set(oracle_labels):
                        raise ValueError('Oracle queries do not match selected batch')
                idxs_lb[q_idxs] = True
                selected_original_indices = q_idxs.copy()
                debug_pool_metrics = None
                if opts.ocil_debug_pool:
                    with acquisition_rng(opts.seed, rd * 16 + 13):
                        debug_pool_metrics = strategy.evaluate_debug_pool(Y_pool)
                if improvement_state is not None:
                    update_started = time.perf_counter()
                    with acquisition_rng(opts.seed, rd * 16 + 11):
                        acquisition_details = strategy.observe(
                            q_idxs, (torch.tensor([oracle_labels[int(i)] for i in q_idxs])
                                     if opts.ocil_observe_per_query else torch.as_tensor(Y_pool)[q_idxs]), round_index=rd
                        )
                    improvement_update_seconds = time.perf_counter() - update_started
                    if debug_pool_metrics is not None:
                        acquisition_details.update(debug_pool_metrics)
                elif opts.alg in ('decal-no-classifier', 'logdet') or opts.ocil_oracle != 'off':
                    acquisition_details = strategy.last_query_details
                    acquisition_details['round'] = rd
                selections.append(q_idxs.tolist())
                strategy.update(idxs_lb)
            else:
                round_total = min(NUM_QUERY, budget - pool_state.labels_total,
                                  pool_state.train_remaining + pool_state.validation_remaining)
                if round_total <= 0:
                    break
                train_quota = NUM_QUERY - opts.val_per_round
                n_train = min(train_quota, round_total, pool_state.train_remaining)
                n_val = min(opts.val_per_round, round_total - n_train, pool_state.validation_remaining)
                remainder = round_total - n_train - n_val
                extra_train = min(remainder, pool_state.train_remaining - n_train)
                n_train += extra_train
                remainder -= extra_train
                n_val += min(remainder, pool_state.validation_remaining - n_val)
                if n_train:
                    with acquisition_rng(opts.seed, rd):
                        if policy is not None:
                            feature_started = time.perf_counter()
                            snapshot = strategy.build_detached_features(
                                budget, pool_state.labels_train, pool_state.labels_val, latest_val_ce)
                            sync_device()
                            feature_seconds = time.perf_counter() - feature_started
                            sampling_started = time.perf_counter()
                            trajectory = policy.sample(snapshot, n_train)
                            sync_device()
                            sampling_seconds = time.perf_counter() - sampling_started
                            q_idxs = validate_query(trajectory.indices, n_train, idxs_lb)
                        else:
                            q_idxs = validate_query(strategy.query(n_train), n_train, idxs_lb)
                else:
                    q_idxs = np.empty(0, dtype=np.int64)
                # Same cumulative validation V is used before and after training.
                pool_state.reveal_next_validation(n_val)
                val_ce_before = validation_cross_entropy(pool_state.validation_original_indices)
                selected_original_indices = pool_state.reveal_training(q_idxs)
                idxs_lb = pool_state.train_mask
                selections.append(selected_original_indices.tolist())
                strategy.update(idxs_lb)
            sync_device()
            acquisition_seconds = time.perf_counter() - started
            if point_loss and opts.ocil_debug_pool and debug_pool_metrics is not None:
                acquisition_seconds -= debug_pool_metrics['debug_pool_seconds']

            # Diagnose within-batch redundancy using the pre-training classifier.
            # Dummy targets keep unlabeled pool labels out of acquisition diagnostics.
            if len(q_idxs) > 1 and opts.ocil_oracle != 'oracle-max-loss':
                sync_device()
                with acquisition_rng(opts.seed, rd * 16 + 12):
                    selected_embeddings = strategy.get_embedding(
                        X_pool[q_idxs], torch.zeros(len(q_idxs), dtype=torch.long)
                    )
                    diversity_metrics = batch_diversity_metrics(selected_embeddings)
                sync_device()

        sync_device()
        started = time.perf_counter()
        strategy.train(reset=True, verbose=False)
        sync_device()
        train_seconds = time.perf_counter() - started
        if pool_state is not None and rd > 0:
            val_ce_after = validation_cross_entropy(pool_state.validation_original_indices)
            if val_ce_before is not None and val_ce_after is not None:
                reward = val_ce_before - val_ce_after
                if not math.isfinite(reward):
                    raise FloatingPointError('Non-finite validation reward')
                latest_val_ce = val_ce_after
                if policy is not None and trajectory is not None:
                    sync_device()
                    update_started = time.perf_counter()
                    with acquisition_rng(opts.seed, rd * 16 + 11):
                        update_metrics = policy.update(snapshot, trajectory, reward)
                    sync_device()
                    policy_update_seconds = time.perf_counter() - update_started
        started = time.perf_counter()
        predictions = strategy.predict(X_te, Y_te)
        sync_device()
        evaluate_seconds = time.perf_counter() - started
        accuracy = (Y_te == predictions).float().mean().item()
        labels_train = pool_state.labels_train if pool_state is not None else int(idxs_lb.sum())
        labels_val = pool_state.labels_val if pool_state is not None else 0
        labels_total = labels_train + labels_val
        history.append(dict(round=rd, labeled=labels_train, labels_train=labels_train,
                            labels_val=labels_val, labels_total=labels_total, accuracy=accuracy,
                            acquisition_seconds=acquisition_seconds, train_seconds=train_seconds,
                            evaluate_seconds=evaluate_seconds, epochs=strategy.epochs_trained,
                            seed=opts.seed, alg=opts.alg, val_ce_before=val_ce_before,
                            val_ce_after=val_ce_after, reward=reward, feature_seconds=feature_seconds,
                            sampling_seconds=sampling_seconds, policy_update_seconds=policy_update_seconds,
                            **diversity_metrics))
        if opts.alg == 'herding' and rd > 0:
            history[-1]['embedding_seconds'] = strategy.feature_seconds
            history[-1]['selection_seconds'] = strategy.selection_seconds
            if opts.mmd_feature_source != 'pixel':
                history[-1]['mmd_acquisition_squared'] = mmd_squared(strategy.mmd_features, idxs_lb)
        elif opts.alg == 'decal' and rd > 0 and opts.ocil_oracle != 'oracle-max-loss':
            history[-1]['embedding_seconds'] = strategy.embedding_seconds
            history[-1]['selection_seconds'] = strategy.selection_seconds
        if mmd_features is not None:
            history[-1]['mmd_squared'] = mmd_squared(mmd_features, idxs_lb)
        if update_metrics is not None:
            for key in ('ppo_epochs_completed', 'ppo_loss', 'ratio_mean', 'ratio_min',
                        'ratio_max', 'clip_fraction', 'conditional_kl',
                        'policy_entropy_normalized', 'gradient_norm', 'advantage'):
                history[-1][key] = update_metrics[key]
        if acquisition_details is not None:
            if opts.alg == 'logdet':
                for key in ('embedding_seconds', 'selection_seconds', 'head_update_seconds', 'gain_mean'):
                    history[-1]['logdet_' + key] = acquisition_details[key]
            if improvement_state is not None:
                history[-1]['improvement_update_seconds'] = improvement_update_seconds
            for key in (
                    'candidate_pool_size', 'exploitation_count', 'exploration_count',
                    'positive_fraction', 'classifier_loss', 'training_skipped',
                    'selected_entropy_mean', 'utility_mean', 'utility_std',
                    'raw_utility_mean', 'raw_utility_std',
                    'exploitation_utility_mean', 'exploration_utility_mean',
                    'positive_utility_fraction', 'pre_update_auroc',
                    'classifier_score_mean', 'classifier_score_std',
                    'guidance_score_mean', 'guidance_score_std',
                    'predicted_utility_mean', 'predicted_utility_std',
                    'pre_update_spearman', 'pre_update_pearson',
                    'ranking_pair_count', 'ranking_training_loss', 'ranking_top_k',
                    'pre_update_pairwise_accuracy', 'pre_update_kendall_tau',
                    'pre_update_precision_at_k', 'pre_update_mean_utility_at_k',
                    'pre_update_mae', 'pre_update_mse',
                    'regression_training_loss', 'regression_update_skipped',
                    'regression_skipped_update_fraction', 'contribution_seconds',
                    'scoring_seconds', 'position_pre_update_auroc_mean',
                    'origin_round', 'target_round', 'future_reference_size',
                    'pending_target_count', 'state_round', 'query_round',
                    'target_positive_rate', 'historical_state_count'):
                history[-1][f'ocil_{key}'] = acquisition_details.get(key)
            for key in ('debug_pool_auroc', 'debug_pool_accuracy', 'debug_pool_size',
                        'debug_pool_positive_fraction', 'debug_pool_seconds', 'oracle_variant',
                        'uses_hidden_pool_labels', 'oracle_pool_positive_fraction',
                        'oracle_pool_loss_mean', 'oracle_pool_loss_median', 'oracle_pool_loss_max',
                        'oracle_selected_loss_mean', 'oracle_selected_loss_median', 'oracle_selected_loss_min'):
                if key in acquisition_details:
                    history[-1][f'ocil_{key}'] = acquisition_details[key]
            if point_loss:
                for key, value in acquisition_details.items():
                    if key.startswith(('point_loss_', 'debug_pool_')) or key in ('replay_size', 'replay_state_rounds'):
                        history[-1][f'ocil_{key}'] = value
        if policy is not None and rd > 0:
            metrics = dict(reward=reward, baseline_before=policy.baseline, baseline_after=policy.baseline,
                           advantage=None, trajectory_log_probability=(float(trajectory.log_probs.sum())
                               if trajectory is not None else None), policy_loss=None, gradient_norm=None)
            if update_metrics is not None:
                metrics.update(update_metrics)
            acquisition_history.append(dict(round=rd, selected_indices=selected_original_indices.tolist(),
                                            **metrics, feature_seconds=feature_seconds,
                                            sampling_seconds=sampling_seconds,
                                            policy_update_seconds=policy_update_seconds,
                                            **diversity_metrics))
        if acquisition_details is not None:
            entry = dict(acquisition_details)
            entry.update(diversity_metrics)
            if opts.ocil_oracle == 'oracle-max-loss':
                entry.update(accuracy=accuracy, acquisition_seconds=acquisition_seconds)
            if improvement_state is not None:
                entry['improvement_update_seconds'] = improvement_update_seconds
            acquisition_history.append(entry)
        # Release snapshots/graphs; checkpoints contain no pool feature tensors.
        snapshot = trajectory = None
        save_round(output, strategy, config, fingerprint, history, selections,
                   pool_state, policy, acquisition_history,
                   improvement_state=improvement_state,
                   strategy_state=strategy_state)
        print(f'{labels_total}\ttrain={labels_train} val={labels_val}'
              f'\ttesting accuracy {accuracy:.6f}', flush=True)
        gc.collect()
    print(f'Results: {output / "metrics.csv"}', flush=True)


if __name__ == '__main__':
    main()
