"""Original OCIL gradient-alignment target from commit 1505dec."""
import torch
from torch.nn import functional as F


def compute_improvement_targets(embeddings, probabilities, labels, mode='median'):
    """Estimate leave-one-out last-layer gradient alignment for a queried batch."""
    if mode not in ('median', 'sign'):
        raise ValueError(f'Unsupported improvement target mode: {mode}')
    if embeddings.ndim != 2 or probabilities.ndim != 2 or labels.ndim != 1:
        raise ValueError('Expected embeddings/probabilities matrices and a labels vector')
    batch_size, classes = probabilities.shape
    if batch_size != len(embeddings) or batch_size != len(labels):
        raise ValueError('Batch dimensions of embeddings, probabilities, and labels differ')
    if classes < 2:
        raise ValueError('At least two classes are required')
    if labels.numel() and ((labels < 0).any() or (labels >= classes).any()):
        raise ValueError('Label outside probability class range')
    if not torch.isfinite(embeddings).all() or not torch.isfinite(probabilities).all():
        raise FloatingPointError('Non-finite inputs for improvement targets')
    if (probabilities < 0).any():
        raise ValueError('Probabilities must be nonnegative')
    if batch_size < 2:
        return None, None

    labels = labels.to(device=probabilities.device, dtype=torch.long)
    embeddings = embeddings.to(device=probabilities.device, dtype=probabilities.dtype)
    residual = probabilities - F.one_hot(labels, num_classes=classes).to(probabilities.dtype)
    gradients = (residual.unsqueeze(2) * embeddings.unsqueeze(1)).flatten(start_dim=1)
    summed_gradient = gradients.sum(dim=0)
    utilities = ((gradients * summed_gradient).sum(dim=1) - gradients.square().sum(dim=1)) / (batch_size - 1)
    if not torch.isfinite(utilities).all():
        raise FloatingPointError('Non-finite improvement utilities')
    threshold = utilities.median() if mode == 'median' else utilities.new_zeros(())
    targets = (utilities > threshold).to(dtype=torch.float32)
    return utilities, targets

